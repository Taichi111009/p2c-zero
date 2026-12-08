#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "core/bitboard_simd.hpp"
#include "core/types.hpp"
#include "eval/eval_common.hpp"
#include "eval/eval_eofm.hpp"
#include "eval/eval_interface.hpp"

namespace p2c::eval {

// =============================================================================
// P2CoreEval: L2-Resident 64-Pattern Linear Core + L1 Spatial-Group Nonlinear
//             Head + Split uint8_t Heteroscedastic Uncertainty (sigma)
//
// Architecture (designed specifically for ARM64 Neoverse N1 1 MiB L2 cache):
//   - 16 pattern types, 64 instances arranged in 8 spatial groups x 8 instances
//     (exact 8 x uint16x8_t NEON registers, zero padding lanes).
//   - Hot linear table: int16_t w[370,791] = 741,582 B (724.2 KiB / stage).
//     Unit: Q3 (1 disc = 1024, 1 SCORE_UNIT = 8). Range +/-32.0 discs/pattern.
//   - L1-resident nonlinear head (180 B / stage, zero extra L2 traffic):
//     Aggregates the 64 pattern weights into 8 spatial group sums g[0..7],
//     then applies an 8 -> 8 (SCReLU) -> 1 residual MLP in registers.
//     Zero-initialized W2 guarantees bit-exact linear equivalence when off.
//   - Cold split uncertainty table: uint8_t var[183,708] = 183,708 B (179.4 KiB)
//     for 8 Stage-1 pattern types (30 instances).
//     NEVER touched in d=1 NWS leaf evaluation (evaluate_d1_child); only read
//     at MPC / static eval nodes (evaluate / evaluate_with_moves).
//   - Total per stage: ~903.8 KiB (< 1 MiB L2). Hot leaf working set: 724.4 KiB.
// =============================================================================

inline const std::array<uint16_t, 256>& p2core_sqrt_lut() noexcept {
    alignas(64) static const std::array<uint16_t, 256> lut = []() {
        std::array<uint16_t, 256> t{};
        t[0] = 0;
        for (int i = 1; i < 256; ++i) {
            // var_sum unit = 64 units/disc^2; idx = clamp((var_sum + 4) >> 3, 1, 255)
            // spans 0.00..5.65 discs in SCORE_UNIT (128/disc).
            t[static_cast<size_t>(i)] = static_cast<uint16_t>(
                std::lround(128.0 * std::sqrt(static_cast<double>(i) / 8.0))
            );
        }
        return t;
    }();
    return lut;
}

class P2CoreEval {
public:
    static constexpr bool kIncremental        = true;
    static constexpr bool kHasSigma           = true;
    static constexpr bool kHasFastGate        = false;
    static constexpr bool kHasRegDiff         = true;
    static constexpr bool kHasCascadeFastGate = false;
    static constexpr bool kHasMoDelta         = true;
    static constexpr bool kNeedsLeafMoves     = false;

    static constexpr int kPrefetchDist        = 0;
    static constexpr int kPrefetchLoc         = 3;

    static constexpr int kNumPlies       = 60;
    static constexpr int kNumStages      = 22;
    static constexpr int kNumTypes       = 16;
    static constexpr int kNumGroups      = 8;
    static constexpr int kGroupSize      = 8;
    static constexpr int kNumPatterns    = kNumGroups * kGroupSize; // 64
    static constexpr int kNumNeonRegs    = 8;                       // 64 / 8 = 8 Q-regs
    static constexpr int kMaxSqPats      = 24;

    // 16 pattern types total state counts:
    //   Group 0 (Edge):        Edge+2X(59049) + Edge+2C(59049)                     = 118,098
    //   Group 1 (CornerCore):  Corner3x3(19683) + Corner3x3+Diag(59049)            =  78,732
    //   Group 2 (CornerWing):  Corner2x5(59049)                                    =  59,049
    //   Group 3 (CornerInner): Corner10_tri(59049) + Inner3x3(19683)               =  78,732
    //   Group 4 (OuterLines):  Line2(6561) + Line3(6561)                           =  13,122
    //   Group 5 (CenterMain):  Line4(6561) + Diag8(6561) + Center2x4(6561)         =  19,683
    //   Group 6 (LongDiags):   Diag7(2187) + Diag6(729)                            =   2,916
    //   Group 7 (ShortDiags):  Diag5(243) + Diag4(81)                              =     324
    static constexpr int kTotalStates    = 370656; // exact sum verified at startup
    // Split uint8_t var states (8 S1 types, 30 instances):
    //   Edge+2X(59049) + Edge+2C(59049) + Corner3x3(19683) + Inner3x3(19683)
    //   + Line2(6561) + Line3(6561) + Line4(6561) + Diag8(6561) = 183,708
    static constexpr int kVarTypes       = 8;
    static constexpr int kVarInsts       = 30;
    static constexpr int kVarStates      = 183708;

    static constexpr int kNlHidden       = 4;
    static constexpr int kWeightScaleQ3  = 1024; // 1 disc = 1024 (8 * SCORE_UNIT)
    static constexpr int kVarScaleQ6     = 64;   // 1 disc^2 = 64 units in uint8_t var

    // Compile-time constant per-type weight offsets (verified in build_tables())
    static constexpr uint32_t kTypeOff[kNumTypes] = {
        0u,      // T00 Edge+2X        (pat 0..3,   grp 0)
        59049u,  // T01 Edge+2C        (pat 4..7,   grp 0)
        118098u, // T02 Corner3x3      (pat 8..11,  grp 1)
        137781u, // T03 Corner3x3+Diag (pat 12..15, grp 1)
        196830u, // T04 Corner2x5      (pat 16..23, grp 2)
        255879u, // T05 Corner10_tri   (pat 24..27, grp 3)
        314928u, // T06 Inner3x3       (pat 28..31, grp 3)
        334611u, // T07 Line2          (pat 32..35, grp 4)
        341172u, // T08 Line3          (pat 36..39, grp 4)
        347733u, // T09 Line4          (pat 40..43, grp 5)
        354294u, // T10 Diag8          (pat 44..45, grp 5)
        360855u, // T11 Center2x4      (pat 46..47, grp 5)
        367416u, // T12 Diag7          (pat 48..51, grp 6)
        369603u, // T13 Diag6          (pat 52..55, grp 6)
        370332u, // T14 Diag5          (pat 56..59, grp 7)
        370575u  // T15 Diag4          (pat 60..63, grp 7)
    };
    static constexpr uint32_t kVarOff_T00 = 0u;
    static constexpr uint32_t kVarOff_T01 = 59049u;
    static constexpr uint32_t kVarOff_T02 = 118098u;
    static constexpr uint32_t kVarOff_T06 = 137781u;
    static constexpr uint32_t kVarOff_T07 = 157464u;
    static constexpr uint32_t kVarOff_T08 = 164025u;
    static constexpr uint32_t kVarOff_T09 = 170586u;
    static constexpr uint32_t kVarOff_T10 = 177147u;

    static constexpr int stage_for_ply(int ply) noexcept {
        return EoFmEval::stage_for_ply(ply);
    }

    struct alignas(16) PreInvertedState {
        alignas(16) uint16_t base[kNumPatterns]{};
    };

    // Hot linear + L1 nonlinear head placed first; cold split var[] placed last
    // so d=1 leaf evaluation only touches the first ~724.4 KiB of StageTable.
    struct alignas(64) StageTable {
        int16_t  w[kTotalStates]{};                    // 741,312 B (723.9 KiB)
        int32_t  linear_bias = 0;                      //       4 B
        int16_t  nl_w1[kNlHidden][kNumGroups]{};       //     128 B (Q8: 256 = 1.0)
        int32_t  nl_b1[kNlHidden]{};                   //      32 B (Q8)
        int16_t  nl_w2[kNlHidden]{};                   //      16 B (Q3 per SCReLU unit)
        uint8_t  nl_enabled = 0;                       //       1 B (0 = bypass head)
        uint8_t  hot_pad[35]{};                        // pad hot block to 64B boundary
        uint8_t  var[kVarStates]{};                    // 183,708 B (179.4 KiB, cold at d=1)
        uint8_t  tail_pad[36]{};                       // exact 64-byte multiple
    };
    static_assert(sizeof(StageTable) % 64 == 0, "P2CoreEval::StageTable must be 64-byte aligned");

    struct alignas(8) P2CoreHeader {
        char     magic[8];        // "P2CORE64"
        uint32_t version;         // 1
        uint32_t num_stages;      // 22
        uint32_t total_states;    // 370656
        uint32_t var_states;      // 183708
        uint64_t payload_bytes;   // kNumStages * sizeof(StageTable)
        uint64_t checksum_fnv1a64;
        uint8_t  reserved[24];
    };
    static_assert(sizeof(P2CoreHeader) == 64, "P2CoreHeader must be 64 bytes");

    struct PatSpec {
        uint8_t  type_id      = 0;
        uint8_t  group_id     = 0;
        uint8_t  num_cells    = 0;
        uint8_t  has_var      = 0;
        uint32_t max_idx      = 0;
        uint32_t empty_idx    = 0;
        uint32_t state_count  = 0;
        uint32_t w_offset     = 0;
        uint32_t var_offset   = 0;
        uint8_t  cells[10]{};
    };

    struct TypeInfo {
        uint8_t  num_cells    = 0;
        uint8_t  group_id     = 0;
        uint8_t  has_var      = 0;
        uint8_t  num_stab     = 0;
        uint32_t state_count  = 0;
        uint32_t w_offset     = 0;
        uint32_t var_offset   = 0;
        uint8_t  stab_perms[8][10]{};
    };

    struct SqPatUpdate {
        uint16_t pow3 = 0;
        uint8_t  pat  = 0;
    };

    struct PatternTables {
        std::array<PatSpec, kNumPatterns>          pats{};
        std::array<TypeInfo, kNumTypes>            types{};
        alignas(16) std::array<uint16_t, kNumPatterns> max_idx_arr{};
        alignas(16) std::array<uint32_t, kNumPatterns> w_off{};
        alignas(16) std::array<uint8_t,  kVarInsts>    var_pat_idx{};
        alignas(16) std::array<uint32_t, kVarInsts>    var_off{};
        std::array<uint8_t, 64>                    sq_count{};
        std::array<std::array<SqPatUpdate, kMaxSqPats>, 64> sq_updates{};
        alignas(16) std::array<std::array<uint16_t, kNumPatterns>, 64> delta_pow3{};
        alignas(16) std::array<std::array<uint16_t, kNumPatterns>, 64> delta_pow3_x2{};
    };

    static const PatternTables& tables() noexcept {
        static const PatternTables tbl = build_tables();
        return tbl;
    }

    struct Weights {
        HugePageBuffer<StageTable> stages;

        Weights() {
            stages.assign(kNumStages, StageTable{});
        }

        size_t memory_bytes() const noexcept {
            return stages.size() * sizeof(StageTable);
        }

        // Symmetrize weights:
        //   - D4 stabilizer orbit only for w[] (preserves tempo/parity/zugzwang)
        //   - G x Z2 combined orbit for var[] (even under color inversion)
        void symmetrize() {
            const auto& tbl = tables();
            uint32_t pow3_arr[11];
            pow3_arr[0] = 1;
            for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;

            for (int tid = 0; tid < kNumTypes; ++tid) {
                const auto& ts = tbl.types[static_cast<size_t>(tid)];
                const int k = ts.num_cells;
                const uint32_t sc = ts.state_count;
                const uint32_t max_i = sc - 1u;
                std::vector<uint8_t> digits(static_cast<size_t>(k), 0);

                auto min_orbit = [&](uint32_t s) noexcept -> uint32_t {
                    uint32_t tmp = s;
                    for (int i = 0; i < k; ++i) {
                        digits[static_cast<size_t>(i)] = static_cast<uint8_t>(tmp % 3u);
                        tmp /= 3u;
                    }
                    uint32_t canon = s;
                    for (int si = 1; si < ts.num_stab; ++si) {
                        uint32_t ps = 0;
                        for (int i = 0; i < k; ++i) {
                            ps += static_cast<uint32_t>(digits[ts.stab_perms[si][i]]) * pow3_arr[i];
                        }
                        if (ps < canon) canon = ps;
                    }
                    return canon;
                };

                std::vector<uint32_t> d4_canon(sc);
                std::vector<uint32_t> gz2_canon;
                if (ts.has_var) gz2_canon.resize(sc);
                for (uint32_t s = 0; s < sc; ++s) {
                    const uint32_t cp = min_orbit(s);
                    d4_canon[s] = cp;
                    if (ts.has_var) {
                        const uint32_t cn = min_orbit(max_i - s);
                        gz2_canon[s] = std::min(cp, cn);
                    }
                }

                for (int st = 0; st < kNumStages; ++st) {
                    auto& tab = stages[static_cast<size_t>(st)];
                    int16_t* wp = tab.w + ts.w_offset;
                    std::vector<int64_t> w_sum(sc, 0);
                    std::vector<uint32_t> w_cnt(sc, 0);
                    for (uint32_t s = 0; s < sc; ++s) {
                        const uint32_t c = d4_canon[s];
                        w_sum[c] += wp[s];
                        w_cnt[c] += 1u;
                    }
                    for (uint32_t s = 0; s < sc; ++s) {
                        const uint32_t c = d4_canon[s];
                        const int64_t avg = std::llround(static_cast<double>(w_sum[c]) / static_cast<double>(w_cnt[c]));
                        wp[s] = static_cast<int16_t>(std::clamp<int64_t>(avg, -32767, 32767));
                    }

                    if (ts.has_var) {
                        uint8_t* vp = tab.var + ts.var_offset;
                        std::vector<uint64_t> v_sum(sc, 0);
                        std::vector<uint32_t> v_cnt(sc, 0);
                        for (uint32_t s = 0; s < sc; ++s) {
                            const uint32_t c = gz2_canon[s];
                            v_sum[c] += vp[s];
                            v_cnt[c] += 1u;
                        }
                        for (uint32_t s = 0; s < sc; ++s) {
                            const uint32_t c = gz2_canon[s];
                            const uint64_t avg = (v_sum[c] + v_cnt[c] / 2u) / v_cnt[c];
                            vp[s] = static_cast<uint8_t>(std::min<uint64_t>(avg, 255u));
                        }
                    }
                }
            }
        }

        bool save(const std::string& path) const {
            if (stages.size() != kNumStages) return false;
            const uint64_t payload = static_cast<uint64_t>(kNumStages) * sizeof(StageTable);
            const uint64_t csum    = fnv1a64(stages.data(), static_cast<size_t>(payload));

            P2CoreHeader hdr{};
            std::memcpy(hdr.magic, "P2CORE64", 8);
            hdr.version          = 1u;
            hdr.num_stages       = static_cast<uint32_t>(kNumStages);
            hdr.total_states     = static_cast<uint32_t>(kTotalStates);
            hdr.var_states       = static_cast<uint32_t>(kVarStates);
            hdr.payload_bytes    = payload;
            hdr.checksum_fnv1a64 = csum;

            FILE* fp = std::fopen(path.c_str(), "wb");
            if (!fp) return false;
            const bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1) &&
                            (std::fwrite(stages.data(), sizeof(StageTable), kNumStages, fp) == kNumStages);
            std::fclose(fp);
            return ok;
        }

        bool load(const std::string& path) {
            FILE* fp = std::fopen(path.c_str(), "rb");
            if (!fp) return false;
            P2CoreHeader hdr{};
            if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1) {
                std::fclose(fp);
                return false;
            }
            const uint64_t expected_payload = static_cast<uint64_t>(kNumStages) * sizeof(StageTable);
            if (std::memcmp(hdr.magic, "P2CORE64", 8) != 0 ||
                hdr.version != 1u ||
                hdr.num_stages != static_cast<uint32_t>(kNumStages) ||
                hdr.total_states != static_cast<uint32_t>(kTotalStates) ||
                hdr.var_states != static_cast<uint32_t>(kVarStates) ||
                hdr.payload_bytes != expected_payload) {
                std::fclose(fp);
                return false;
            }
            HugePageBuffer<StageTable> tmp(kNumStages);
            if (std::fread(tmp.data(), sizeof(StageTable), kNumStages, fp) != kNumStages) {
                std::fclose(fp);
                return false;
            }
            std::fclose(fp);
            if (fnv1a64(tmp.data(), static_cast<size_t>(expected_payload)) != hdr.checksum_fnv1a64) {
                return false;
            }
            stages = std::move(tmp);
            return true;
        }
    };

    // Convert existing EoFmEval::Weights (12 shared pattern types) into P2CoreEval::Weights
    // for zero-training warm-start & direct speed/accuracy A/B benchmarking.
    static std::shared_ptr<Weights> convert_from_eofm(const EoFmEval::Weights& src) {
        auto dst = std::make_shared<Weights>();
        const auto& et = EoFmEval::tables();
        const auto& pt = tables();

        // Map EoFm type_id -> P2Core type_id (12 shared pattern types):
        // EoFm:   0:Edge+2X, 1:Edge+2C, 2:Corner3x3, 3:Diag8, 4:Line2, 5:Line3, 6:Line4,
        //         7:Corner2x5, 8:Corner3x3+Diag, 9:Corner10_tri, 10:Diag7, 11:Diag6
        // P2Core: 0:Edge+2X, 1:Edge+2C, 2:Corner3x3, 3:Corner3x3+Diag, 4:Corner2x5,
        //         5:Corner10_tri, 6:Inner3x3, 7:Line2, 8:Line3, 9:Line4, 10:Diag8,
        //         11:Center2x4, 12:Diag7, 13:Diag6, 14:Diag5, 15:Diag4
        static constexpr int kEoFmToP2CoreType[EoFmEval::kNumTypes] = {
            0,  // 0: Edge+2X
            1,  // 1: Edge+2C
            2,  // 2: Corner3x3
            10, // 3: Diag8
            7,  // 4: Line2
            8,  // 5: Line3
            9,  // 6: Line4
            4,  // 7: Corner2x5
            3,  // 8: Corner3x3+Diag
            5,  // 9: Corner10_tri
            12, // 10: Diag7
            13  // 11: Diag6
        };

        for (int st = 0; st < kNumStages; ++st) {
            const auto& stab = src.stages[static_cast<size_t>(st)];
            auto& dtab       = dst->stages[static_cast<size_t>(st)];
            // EoFm linear weights are Q4 (2048/disc), P2Core is Q3 (1024/disc) -> divide by 2
            dtab.linear_bias = asr32<1>(stab.linear_bias + 1);
            dtab.nl_enabled  = 0u;

            for (int etid = 0; etid < EoFmEval::kNumTypes; ++etid) {
                const int ptid = kEoFmToP2CoreType[etid];
                const auto& ets = et.types[static_cast<size_t>(etid)];
                const auto& pts = pt.types[static_cast<size_t>(ptid)];
                const uint32_t sc = ets.state_count;
                if (sc != pts.state_count) continue;

                int16_t* dw = dtab.w + pts.w_offset;
                if (ets.stage_group == 0) {
                    const auto* sw = stab.s1 + ets.table_offset;
                    uint8_t* dv = pts.has_var ? (dtab.var + pts.var_offset) : nullptr;
                    for (uint32_t s = 0; s < sc; ++s) {
                        const int32_t wq3 = asr32<1>(static_cast<int32_t>(sw[s].w_tilde) + 1);
                        dw[s] = static_cast<int16_t>(std::clamp<int32_t>(wq3, -32767, 32767));
                        if (dv) {
                            // EoFm var: 2048 units/disc^2 -> P2Core var: 64 units/disc^2 (>> 5)
                            const uint32_t vq6 = (static_cast<uint32_t>(sw[s].var) + 16u) >> 5;
                            dv[s] = static_cast<uint8_t>(std::min<uint32_t>(vq6, 255u));
                        }
                    }
                } else {
                    const int16_t* sw = stab.s2 + ets.table_offset;
                    for (uint32_t s = 0; s < sc; ++s) {
                        const int32_t wq3 = asr32<1>(static_cast<int32_t>(sw[s]) + 1);
                        dw[s] = static_cast<int16_t>(std::clamp<int32_t>(wq3, -32767, 32767));
                    }
                }
            }
        }
        return dst;
    }

    explicit P2CoreEval(std::shared_ptr<const Weights> weights = nullptr,
                        bool use_nl_head = true,
                        bool use_sigma   = true)
        : weights_(weights ? std::move(weights) : std::make_shared<Weights>()),
          use_nl_head_(use_nl_head),
          use_sigma_(use_sigma) {
        reset(0ULL, 0ULL);
    }

    void set_use_nl_head(bool v) noexcept { use_nl_head_ = v; }
    void set_use_sigma(bool v) noexcept   { use_sigma_   = v; }
    bool use_nl_head() const noexcept     { return use_nl_head_; }
    bool use_sigma() const noexcept       { return use_sigma_; }
    const std::shared_ptr<const Weights>& weights() const noexcept { return weights_; }

    void reset(uint64_t P, uint64_t O) noexcept {
        stm_ = 0u;
        const auto& tbl = tables();
        for (int p = 0; p < kNumPatterns; ++p) {
            idx_[p] = static_cast<uint16_t>(tbl.pats[static_cast<size_t>(p)].empty_idx);
        }
        uint64_t m = P;
        while (m) {
            const int sq = __builtin_ctzll(m);
            m &= (m - 1ULL);
            const uint8_t cnt = tbl.sq_count[static_cast<size_t>(sq)];
            const auto& lst   = tbl.sq_updates[static_cast<size_t>(sq)];
            for (uint8_t i = 0; i < cnt; ++i) {
                idx_[lst[i].pat] = static_cast<uint16_t>(idx_[lst[i].pat] - lst[i].pow3);
            }
        }
        m = O;
        while (m) {
            const int sq = __builtin_ctzll(m);
            m &= (m - 1ULL);
            const uint8_t cnt = tbl.sq_count[static_cast<size_t>(sq)];
            const auto& lst   = tbl.sq_updates[static_cast<size_t>(sq)];
            for (uint8_t i = 0; i < cnt; ++i) {
                idx_[lst[i].pat] = static_cast<uint16_t>(idx_[lst[i].pat] + lst[i].pow3);
            }
        }
    }

    void make_move(uint64_t /*P*/, uint64_t /*O*/, int sq, uint64_t flipped) noexcept {
        apply_move_delta(sq, flipped, stm_ != 0u);
        stm_ ^= 1u;
    }

    void unmake_move(uint64_t /*P*/, uint64_t /*O*/, int sq, uint64_t flipped) noexcept {
        stm_ ^= 1u;
        apply_move_delta(sq, flipped, stm_ == 0u);
    }

    void make_pass() noexcept   { stm_ ^= 1u; }
    void unmake_pass() noexcept { stm_ ^= 1u; }

    void prepare_d1_state(PreInvertedState& st) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (stm_ == 0u) {
            const uint16_t* mp = tables().max_idx_arr.data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                vst1q_u16(st.base + off, vsubq_u16(vld1q_u16(mp + off), vld1q_u16(idx_ + off)));
            }
        } else {
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                vst1q_u16(st.base + off, vld1q_u16(idx_ + off));
            }
        }
#else
        if (stm_ == 0u) {
            const auto& mp = tables().max_idx_arr;
            for (int p = 0; p < kNumPatterns; ++p) {
                st.base[p] = static_cast<uint16_t>(mp[p] - idx_[p]);
            }
        } else {
            std::memcpy(st.base, idx_, sizeof(idx_));
        }
#endif
    }

    // E10-A: Prepare d=2 side-to-move effective state E_2 for zero-unmake d=2 -> d=1 chaining.
    void prepare_d2_state(PreInvertedState& e2) const noexcept {
        compute_current_eff(e2.base);
    }

    // E10-A: Compute d=1 child PreInvertedState directly from d=2 E_2 without mutating idx_:
    //   d1_out.base = max_idx - E_1 = E_2 - delta_pow3[sq] - sum_{f in flipped} 2*delta_pow3[f]
    static void compute_d2_to_d1_state(const PreInvertedState& e2, int sq, uint64_t flipped,
                                       PreInvertedState& d1_out) noexcept {
        const auto& tbl = tables();
#if defined(__ARM_NEON) || defined(__aarch64__)
        const uint16_t* __restrict dp_sq = tbl.delta_pow3[static_cast<size_t>(sq)].data();
        const uint16_t* __restrict e2p   = e2.base;
        uint16_t*       __restrict outp  = d1_out.base;
        const uint64_t fl_rem = flipped & (flipped - 1ULL);
        if (__builtin_expect(fl_rem == 0ULL, 1)) {
            const uint16_t* __restrict dp1 = tbl.delta_pow3_x2[__builtin_ctzll(flipped)].data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                const uint16x8_t s = vsubq_u16(vld1q_u16(e2p + off), vld1q_u16(dp_sq + off));
                vst1q_u16(outp + off, vsubq_u16(s, vld1q_u16(dp1 + off)));
            }
            return;
        }
        if (__builtin_expect((fl_rem & (fl_rem - 1ULL)) == 0ULL, 1)) {
            const uint16_t* __restrict dp1 = tbl.delta_pow3_x2[__builtin_ctzll(flipped)].data();
            const uint16_t* __restrict dp2 = tbl.delta_pow3_x2[63 - __builtin_clzll(flipped)].data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                const uint16x8_t s0 = vsubq_u16(vld1q_u16(e2p + off), vld1q_u16(dp_sq + off));
                const uint16x8_t s1 = vaddq_u16(vld1q_u16(dp1 + off), vld1q_u16(dp2 + off));
                vst1q_u16(outp + off, vsubq_u16(s0, s1));
            }
            return;
        }
        uint16x8_t v[kNumNeonRegs];
        for (int k = 0; k < kNumNeonRegs; ++k) {
            const int off = k * 8;
            v[k] = vsubq_u16(vld1q_u16(e2p + off), vld1q_u16(dp_sq + off));
        }
        uint64_t f = flipped;
        do {
            const uint16_t* __restrict dp = tbl.delta_pow3_x2[__builtin_ctzll(f)].data();
            f &= (f - 1ULL);
            for (int k = 0; k < kNumNeonRegs; ++k) {
                v[k] = vsubq_u16(v[k], vld1q_u16(dp + k * 8));
            }
        } while (f);
        for (int k = 0; k < kNumNeonRegs; ++k) vst1q_u16(outp + k * 8, v[k]);
#else
        std::memcpy(d1_out.base, e2.base, sizeof(e2.base));
        const uint8_t cnt = tbl.sq_count[static_cast<size_t>(sq)];
        const auto& lst   = tbl.sq_updates[static_cast<size_t>(sq)];
        for (uint8_t i = 0; i < cnt; ++i) {
            d1_out.base[lst[i].pat] = static_cast<uint16_t>(d1_out.base[lst[i].pat] - lst[i].pow3);
        }
        uint64_t f = flipped;
        while (f) {
            const int fsq = __builtin_ctzll(f);
            f &= (f - 1ULL);
            const uint8_t fcnt = tbl.sq_count[static_cast<size_t>(fsq)];
            const auto& flst   = tbl.sq_updates[static_cast<size_t>(fsq)];
            for (uint8_t i = 0; i < fcnt; ++i) {
                d1_out.base[flst[i].pat] = static_cast<uint16_t>(d1_out.base[flst[i].pat] - (flst[i].pow3 << 1));
            }
        }
#endif
    }

    // Ultra-fast d=1 NWS leaf evaluator:
    //   - Zero make/unmake mutation, zero stack eff[64] on ARM64 NEON
    //   - Touches ONLY hot w[] (724 KiB) + L1 NL head (180 B)
    //   - NEVER reads cold var[] (returns sigma = 0)
    //   - Bit-exact match with evaluate() score (PV/NWS 100% consistent)
    EvalOutput evaluate_d1_child(const PreInvertedState& st, int sq, uint64_t flipped,
                                 uint64_t /*cP*/, uint64_t /*cO*/, int child_ply,
                                 int /*alpha*/, int /*beta*/, int /*fg_margin*/,
                                 bool /*use_fg*/, uint64_t /*c_moves*/ = ~0ULL) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t v[kNumNeonRegs];
        compute_d1_regs(st, sq, flipped, v);
        const int16_t sc = eval_score_from_regs(child_ply, v);
        return EvalOutput{sc, 0u};
#else
        alignas(16) uint16_t eff[kNumPatterns];
        compute_d1_eff(st, sq, flipped, eff);
        const int16_t sc = eval_score_from_eff(child_ply, eff);
        return EvalOutput{sc, 0u};
#endif
    }

    // Fast 1-ply move ordering delta score (linear 64-pattern sum only, zero NL head, zero var)
    int16_t eval_mo_delta_neon(const PreInvertedState& st, int sq, uint64_t flipped,
                               int child_ply) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t v[kNumNeonRegs];
        compute_d1_regs(st, sq, flipped, v);
        return eval_linear_from_regs(child_ply, v);
#else
        alignas(16) uint16_t eff[kNumPatterns];
        compute_d1_eff(st, sq, flipped, eff);
        const auto& tab = weights_->stages[static_cast<size_t>(stage_for_ply(child_ply))];
        const int16_t*  wp = tab.w;
        const uint32_t* wo = tables().w_off.data();
        int32_t s0 = tab.linear_bias, s1 = 0, s2 = 0, s3 = 0;
        for (int p = 0; p < kNumPatterns; p += 4) {
            s0 += static_cast<int32_t>(wp[wo[p + 0] + eff[p + 0]]);
            s1 += static_cast<int32_t>(wp[wo[p + 1] + eff[p + 1]]);
            s2 += static_cast<int32_t>(wp[wo[p + 2] + eff[p + 2]]);
            s3 += static_cast<int32_t>(wp[wo[p + 3] + eff[p + 3]]);
        }
        const int32_t sum = (s0 + s1) + (s2 + s3);
        return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(sum + 4), -SCORE_MAX, SCORE_MAX));
#endif
    }

    EvalOutput evaluate_with_moves(uint64_t /*P*/, uint64_t /*O*/, int ply,
                                   uint64_t /*mP_known*/) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t v[kNumNeonRegs];
        compute_current_regs(v);
        return eval_full_with_sigma_regs(ply, v);
#else
        alignas(16) uint16_t eff[kNumPatterns];
        compute_current_eff(eff);
        return eval_full_with_sigma(ply, eff);
#endif
    }

    EvalOutput evaluate(uint64_t P, uint64_t O, int ply) const noexcept {
        return evaluate_with_moves(P, O, ply, ~0ULL);
    }

    EvalOutput evaluate_stateless(uint64_t P, uint64_t O, int ply) const noexcept {
        P2CoreEval tmp(weights_, use_nl_head_, use_sigma_);
        tmp.reset(P, O);
        return tmp.evaluate(P, O, ply);
    }

    EvalOutput evaluate_stateless_fast(uint64_t P, uint64_t O, int ply) const noexcept {
        P2CoreEval tmp(weights_, false, false);
        tmp.reset(P, O);
        alignas(16) uint16_t eff[kNumPatterns];
        tmp.compute_current_eff(eff);
        const auto& tab = weights_->stages[static_cast<size_t>(stage_for_ply(ply))];
        const int16_t*  wp = tab.w;
        const uint32_t* wo = tables().w_off.data();
        int32_t sum = tab.linear_bias;
        for (int p = 0; p < kNumPatterns; ++p) {
            sum += static_cast<int32_t>(wp[wo[p] + eff[p]]);
        }
        const int16_t sc = static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(sum + 4), -SCORE_MAX, SCORE_MAX));
        return EvalOutput{sc, 0u};
    }

    EvalOutput evaluate_lazy(uint64_t P, uint64_t O, int ply,
                             int /*alpha*/, int /*beta*/, int /*margin*/,
                             bool& out_lazy_hit) const noexcept {
        out_lazy_hit = false;
        return evaluate(P, O, ply);
    }

    // Helper for training / diagnostics: extract exact 64 effective indices from (P, O)
    static void extract_indices(uint64_t P, uint64_t O, uint16_t out_eff[kNumPatterns]) noexcept {
        const auto& tbl = tables();
        for (int p = 0; p < kNumPatterns; ++p) {
            out_eff[p] = static_cast<uint16_t>(tbl.pats[static_cast<size_t>(p)].empty_idx);
        }
        uint64_t m = P;
        while (m) {
            const int sq = __builtin_ctzll(m);
            m &= (m - 1ULL);
            const uint8_t cnt = tbl.sq_count[static_cast<size_t>(sq)];
            const auto& lst   = tbl.sq_updates[static_cast<size_t>(sq)];
            for (uint8_t i = 0; i < cnt; ++i) {
                out_eff[lst[i].pat] = static_cast<uint16_t>(out_eff[lst[i].pat] - lst[i].pow3);
            }
        }
        m = O;
        while (m) {
            const int sq = __builtin_ctzll(m);
            m &= (m - 1ULL);
            const uint8_t cnt = tbl.sq_count[static_cast<size_t>(sq)];
            const auto& lst   = tbl.sq_updates[static_cast<size_t>(sq)];
            for (uint8_t i = 0; i < cnt; ++i) {
                out_eff[lst[i].pat] = static_cast<uint16_t>(out_eff[lst[i].pat] + lst[i].pow3);
            }
        }
    }

private:
    void apply_move_delta(int sq, uint64_t flipped, bool add_dir) noexcept {
        const auto& tbl = tables();
#if defined(__ARM_NEON) || defined(__aarch64__)
        const uint16_t* __restrict dp_sq = tbl.delta_pow3[static_cast<size_t>(sq)].data();
        const uint64_t fl_rem = flipped & (flipped - 1ULL);
        if (add_dir) {
            if (__builtin_expect(fl_rem == 0ULL, 1)) {
                const uint16_t* __restrict dp1 = tbl.delta_pow3_x2[__builtin_ctzll(flipped)].data();
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    const int off = k * 8;
                    const uint16x8_t s = vaddq_u16(vld1q_u16(idx_ + off), vld1q_u16(dp_sq + off));
                    vst1q_u16(idx_ + off, vaddq_u16(s, vld1q_u16(dp1 + off)));
                }
                return;
            }
            if (__builtin_expect((fl_rem & (fl_rem - 1ULL)) == 0ULL, 1)) {
                const uint16_t* __restrict dp1 = tbl.delta_pow3_x2[__builtin_ctzll(flipped)].data();
                const uint16_t* __restrict dp2 = tbl.delta_pow3_x2[63 - __builtin_clzll(flipped)].data();
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    const int off = k * 8;
                    const uint16x8_t s0 = vaddq_u16(vld1q_u16(idx_ + off), vld1q_u16(dp_sq + off));
                    const uint16x8_t s1 = vaddq_u16(vld1q_u16(dp1 + off),  vld1q_u16(dp2 + off));
                    vst1q_u16(idx_ + off, vaddq_u16(s0, s1));
                }
                return;
            }
            uint16x8_t v[kNumNeonRegs];
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                v[k] = vaddq_u16(vld1q_u16(idx_ + off), vld1q_u16(dp_sq + off));
            }
            uint64_t f = flipped;
            do {
                const uint16_t* __restrict dp = tbl.delta_pow3_x2[__builtin_ctzll(f)].data();
                f &= (f - 1ULL);
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    v[k] = vaddq_u16(v[k], vld1q_u16(dp + k * 8));
                }
            } while (f);
            for (int k = 0; k < kNumNeonRegs; ++k) vst1q_u16(idx_ + k * 8, v[k]);
        } else {
            if (__builtin_expect(fl_rem == 0ULL, 1)) {
                const uint16_t* __restrict dp1 = tbl.delta_pow3_x2[__builtin_ctzll(flipped)].data();
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    const int off = k * 8;
                    const uint16x8_t s = vsubq_u16(vld1q_u16(idx_ + off), vld1q_u16(dp_sq + off));
                    vst1q_u16(idx_ + off, vsubq_u16(s, vld1q_u16(dp1 + off)));
                }
                return;
            }
            if (__builtin_expect((fl_rem & (fl_rem - 1ULL)) == 0ULL, 1)) {
                const uint16_t* __restrict dp1 = tbl.delta_pow3_x2[__builtin_ctzll(flipped)].data();
                const uint16_t* __restrict dp2 = tbl.delta_pow3_x2[63 - __builtin_clzll(flipped)].data();
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    const int off = k * 8;
                    const uint16x8_t s0 = vsubq_u16(vld1q_u16(idx_ + off), vld1q_u16(dp_sq + off));
                    const uint16x8_t s1 = vaddq_u16(vld1q_u16(dp1 + off),  vld1q_u16(dp2 + off));
                    vst1q_u16(idx_ + off, vsubq_u16(s0, s1));
                }
                return;
            }
            uint16x8_t v[kNumNeonRegs];
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                v[k] = vsubq_u16(vld1q_u16(idx_ + off), vld1q_u16(dp_sq + off));
            }
            uint64_t f = flipped;
            do {
                const uint16_t* __restrict dp = tbl.delta_pow3_x2[__builtin_ctzll(f)].data();
                f &= (f - 1ULL);
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    v[k] = vsubq_u16(v[k], vld1q_u16(dp + k * 8));
                }
            } while (f);
            for (int k = 0; k < kNumNeonRegs; ++k) vst1q_u16(idx_ + k * 8, v[k]);
        }
#else
        const uint8_t cnt = tbl.sq_count[static_cast<size_t>(sq)];
        const auto& lst   = tbl.sq_updates[static_cast<size_t>(sq)];
        if (add_dir) {
            for (uint8_t i = 0; i < cnt; ++i) {
                idx_[lst[i].pat] = static_cast<uint16_t>(idx_[lst[i].pat] + lst[i].pow3);
            }
            uint64_t f = flipped;
            while (f) {
                const int fsq = __builtin_ctzll(f);
                f &= (f - 1ULL);
                const uint8_t fcnt = tbl.sq_count[static_cast<size_t>(fsq)];
                const auto& flst   = tbl.sq_updates[static_cast<size_t>(fsq)];
                for (uint8_t i = 0; i < fcnt; ++i) {
                    idx_[flst[i].pat] = static_cast<uint16_t>(idx_[flst[i].pat] + (flst[i].pow3 << 1));
                }
            }
        } else {
            for (uint8_t i = 0; i < cnt; ++i) {
                idx_[lst[i].pat] = static_cast<uint16_t>(idx_[lst[i].pat] - lst[i].pow3);
            }
            uint64_t f = flipped;
            while (f) {
                const int fsq = __builtin_ctzll(f);
                f &= (f - 1ULL);
                const uint8_t fcnt = tbl.sq_count[static_cast<size_t>(fsq)];
                const auto& flst   = tbl.sq_updates[static_cast<size_t>(fsq)];
                for (uint8_t i = 0; i < fcnt; ++i) {
                    idx_[flst[i].pat] = static_cast<uint16_t>(idx_[flst[i].pat] - (flst[i].pow3 << 1));
                }
            }
        }
#endif
    }

    inline void compute_current_eff(uint16_t eff[kNumPatterns]) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (stm_ == 0u) {
            for (int k = 0; k < kNumNeonRegs; ++k) {
                vst1q_u16(eff + k * 8, vld1q_u16(idx_ + k * 8));
            }
        } else {
            const uint16_t* mp = tables().max_idx_arr.data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                vst1q_u16(eff + off, vsubq_u16(vld1q_u16(mp + off), vld1q_u16(idx_ + off)));
            }
        }
#else
        if (stm_ == 0u) {
            std::memcpy(eff, idx_, sizeof(idx_));
        } else {
            const auto& mp = tables().max_idx_arr;
            for (int p = 0; p < kNumPatterns; ++p) {
                eff[p] = static_cast<uint16_t>(mp[p] - idx_[p]);
            }
        }
#endif
    }

    inline void compute_d1_eff(const PreInvertedState& st, int sq, uint64_t flipped,
                               uint16_t eff[kNumPatterns]) const noexcept {
        const auto& tbl = tables();
#if defined(__ARM_NEON) || defined(__aarch64__)
        const uint16_t* dp_sq = tbl.delta_pow3[static_cast<size_t>(sq)].data();
        uint16x8_t v[kNumNeonRegs];
        for (int k = 0; k < kNumNeonRegs; ++k) {
            const int off = k * 8;
            v[k] = vaddq_u16(vld1q_u16(st.base + off), vld1q_u16(dp_sq + off));
        }
        uint64_t f = flipped;
        while (f) {
            const int fsq = __builtin_ctzll(f);
            f &= (f - 1ULL);
            const uint16_t* dp = tbl.delta_pow3[static_cast<size_t>(fsq)].data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const uint16x8_t d = vld1q_u16(dp + k * 8);
                v[k] = vaddq_u16(v[k], vaddq_u16(d, d));
            }
        }
        for (int k = 0; k < kNumNeonRegs; ++k) vst1q_u16(eff + k * 8, v[k]);
#else
        std::memcpy(eff, st.base, sizeof(st.base));
        const uint8_t cnt = tbl.sq_count[static_cast<size_t>(sq)];
        const auto& lst   = tbl.sq_updates[static_cast<size_t>(sq)];
        for (uint8_t i = 0; i < cnt; ++i) {
            eff[lst[i].pat] = static_cast<uint16_t>(eff[lst[i].pat] + lst[i].pow3);
        }
        uint64_t f = flipped;
        while (f) {
            const int fsq = __builtin_ctzll(f);
            f &= (f - 1ULL);
            const uint8_t fcnt = tbl.sq_count[static_cast<size_t>(fsq)];
            const auto& flst   = tbl.sq_updates[static_cast<size_t>(fsq)];
            for (uint8_t i = 0; i < fcnt; ++i) {
                eff[flst[i].pat] = static_cast<uint16_t>(eff[flst[i].pat] + (flst[i].pow3 << 1));
            }
        }
#endif
    }

    // E10-A: 64-bit GPR (4 x uint16_t) gather helpers with compile-time constant base pointers
    static inline int32_t sum4_same_type(const int16_t* __restrict base, uint64_t pack4) noexcept {
        const int32_t w0 = static_cast<int32_t>(base[ pack4        & 0xFFFFu]);
        const int32_t w1 = static_cast<int32_t>(base[(pack4 >> 16) & 0xFFFFu]);
        const int32_t w2 = static_cast<int32_t>(base[(pack4 >> 32) & 0xFFFFu]);
        const int32_t w3 = static_cast<int32_t>(base[ pack4 >> 48           ]);
        return (w0 + w1) + (w2 + w3);
    }

    static inline int32_t sum4_split22(const int16_t* __restrict b0,
                                       const int16_t* __restrict b1, uint64_t pack4) noexcept {
        const int32_t w0 = static_cast<int32_t>(b0[ pack4        & 0xFFFFu]);
        const int32_t w1 = static_cast<int32_t>(b0[(pack4 >> 16) & 0xFFFFu]);
        const int32_t w2 = static_cast<int32_t>(b1[(pack4 >> 32) & 0xFFFFu]);
        const int32_t w3 = static_cast<int32_t>(b1[ pack4 >> 48           ]);
        return (w0 + w1) + (w2 + w3);
    }

    static inline uint32_t sum4_u8_same_type(const uint8_t* __restrict base, uint64_t pack4) noexcept {
        return static_cast<uint32_t>(base[ pack4        & 0xFFFFu]) +
               static_cast<uint32_t>(base[(pack4 >> 16) & 0xFFFFu]) +
               static_cast<uint32_t>(base[(pack4 >> 32) & 0xFFFFu]) +
               static_cast<uint32_t>(base[ pack4 >> 48           ]);
    }

    static inline uint32_t sum2_u8_low(const uint8_t* __restrict base, uint64_t pack4) noexcept {
        return static_cast<uint32_t>(base[ pack4        & 0xFFFFu]) +
               static_cast<uint32_t>(base[(pack4 >> 16) & 0xFFFFu]);
    }

#if defined(__ARM_NEON) || defined(__aarch64__)
    inline void compute_current_regs(uint16x8_t v[kNumNeonRegs]) const noexcept {
        if (stm_ == 0u) {
            for (int k = 0; k < kNumNeonRegs; ++k) {
                v[k] = vld1q_u16(idx_ + k * 8);
            }
        } else {
            const uint16_t* __restrict mp = tables().max_idx_arr.data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                v[k] = vsubq_u16(vld1q_u16(mp + off), vld1q_u16(idx_ + off));
            }
        }
    }

    inline void compute_d1_regs(const PreInvertedState& st, int sq, uint64_t flipped,
                                uint16x8_t v[kNumNeonRegs]) const noexcept {
        const auto& tbl = tables();
        const uint16_t* __restrict dp_sq = tbl.delta_pow3[static_cast<size_t>(sq)].data();
        const uint16_t* __restrict basep = st.base;

        const uint64_t fl_rem = flipped & (flipped - 1ULL);
        if (__builtin_expect(fl_rem == 0ULL, 1)) {
            const uint16_t* __restrict dp1 = tbl.delta_pow3_x2[__builtin_ctzll(flipped)].data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                const uint16x8_t s = vaddq_u16(vld1q_u16(basep + off), vld1q_u16(dp_sq + off));
                v[k] = vaddq_u16(s, vld1q_u16(dp1 + off));
            }
            return;
        }
        if (__builtin_expect((fl_rem & (fl_rem - 1ULL)) == 0ULL, 1)) {
            const uint16_t* __restrict dp1 = tbl.delta_pow3_x2[__builtin_ctzll(flipped)].data();
            const uint16_t* __restrict dp2 = tbl.delta_pow3_x2[63 - __builtin_clzll(flipped)].data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                const uint16x8_t s0 = vaddq_u16(vld1q_u16(basep + off), vld1q_u16(dp_sq + off));
                const uint16x8_t s1 = vaddq_u16(vld1q_u16(dp1 + off),   vld1q_u16(dp2 + off));
                v[k] = vaddq_u16(s0, s1);
            }
            return;
        }
        for (int k = 0; k < kNumNeonRegs; ++k) {
            const int off = k * 8;
            v[k] = vaddq_u16(vld1q_u16(basep + off), vld1q_u16(dp_sq + off));
        }
        uint64_t f = flipped;
        do {
            const uint16_t* __restrict dp = tbl.delta_pow3_x2[__builtin_ctzll(f)].data();
            f &= (f - 1ULL);
            for (int k = 0; k < kNumNeonRegs; ++k) {
                v[k] = vaddq_u16(v[k], vld1q_u16(dp + k * 8));
            }
        } while (f);
    }

    static inline int32_t eval_nl_head_neon(const StageTable& tab,
                                            int32x4_t vg0, int32x4_t vg1) noexcept {
        // vrshrq_n_s32(g, 7) is bit-exact with asr32<7>(g + 64) for all int32_t
        const int16x8_t raw_x = vcombine_s16(vqmovn_s32(vrshrq_n_s32(vg0, 7)),
                                             vqmovn_s32(vrshrq_n_s32(vg1, 7)));
        const int16x8_t vx    = vminq_s16(vmaxq_s16(raw_x, vdupq_n_s16(-255)), vdupq_n_s16(255));
        const int16x4_t vx_lo = vget_low_s16(vx);

        auto dot8 = [&](const int16_t* w1) noexcept -> int32x4_t {
            const int16x8_t vw = vld1q_s16(w1);
            return vmlal_high_s16(vmull_s16(vget_low_s16(vw), vx_lo), vw, vx);
        };
        const int32x4_t p0  = dot8(tab.nl_w1[0]);
        const int32x4_t p1  = dot8(tab.nl_w1[1]);
        const int32x4_t p2  = dot8(tab.nl_w1[2]);
        const int32x4_t p3  = dot8(tab.nl_w1[3]);
        const int32x4_t z4  = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
        const int32x4_t vz  = vaddq_s32(vld1q_s32(tab.nl_b1), z4);

        const int32x4_t va  = vminq_s32(vmaxq_s32(vshrq_n_s32(vz, 8), vdupq_n_s32(0)), vdupq_n_s32(127));
        const int32x4_t vs  = vshrq_n_s32(vmulq_s32(va, va), 3);
        const int32x4_t vw2 = vmovl_s16(vld1_s16(tab.nl_w2));
        const int32_t nl_q3 = vaddvq_s32(vmulq_s32(vw2, vs));
        return asr32<4>(nl_q3 + 8);
    }

    inline int16_t eval_linear_from_regs(int ply, const uint16x8_t v[kNumNeonRegs]) const noexcept {
        const auto& tab = weights_->stages[static_cast<size_t>(stage_for_ply(ply))];
        const int16_t* __restrict wp = tab.w;

        auto extract_u64 = [](uint16x8_t r, uint64_t& lo, uint64_t& hi) noexcept {
            const uint64x2_t u = vreinterpretq_u64_u16(r);
            lo = vgetq_lane_u64(u, 0);
            hi = vgetq_lane_u64(u, 1);
        };
        uint64_t l0, h0, l1, h1, l2, h2, l3, h3, l4, h4, l5, h5, l6, h6, l7, h7;
        extract_u64(v[0], l0, h0); extract_u64(v[1], l1, h1);
        extract_u64(v[2], l2, h2); extract_u64(v[3], l3, h3);
        extract_u64(v[4], l4, h4); extract_u64(v[5], l5, h5);
        extract_u64(v[6], l6, h6); extract_u64(v[7], l7, h7);

        const int32_t g0 = sum4_same_type(wp + kTypeOff[0],  l0) + sum4_same_type(wp + kTypeOff[1],  h0);
        const int32_t g1 = sum4_same_type(wp + kTypeOff[2],  l1) + sum4_same_type(wp + kTypeOff[3],  h1);
        const int32_t g2 = sum4_same_type(wp + kTypeOff[4],  l2) + sum4_same_type(wp + kTypeOff[4],  h2);
        const int32_t g3 = sum4_same_type(wp + kTypeOff[5],  l3) + sum4_same_type(wp + kTypeOff[6],  h3);
        const int32_t g4 = sum4_same_type(wp + kTypeOff[7],  l4) + sum4_same_type(wp + kTypeOff[8],  h4);
        const int32_t g5 = sum4_same_type(wp + kTypeOff[9],  l5) + sum4_split22(wp + kTypeOff[10], wp + kTypeOff[11], h5);
        const int32_t g6 = sum4_same_type(wp + kTypeOff[12], l6) + sum4_same_type(wp + kTypeOff[13], h6);
        const int32_t g7 = sum4_same_type(wp + kTypeOff[14], l7) + sum4_same_type(wp + kTypeOff[15], h7);

        const int32_t total_q3 = tab.linear_bias + ((g0 + g1) + (g2 + g3)) + ((g4 + g5) + (g6 + g7));
        return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
    }

    inline int16_t eval_score_from_regs(int ply, const uint16x8_t v[kNumNeonRegs]) const noexcept {
        const auto& tab = weights_->stages[static_cast<size_t>(stage_for_ply(ply))];
        const int16_t* __restrict wp = tab.w;

        auto extract_u64 = [](uint16x8_t r, uint64_t& lo, uint64_t& hi) noexcept {
            const uint64x2_t u = vreinterpretq_u64_u16(r);
            lo = vgetq_lane_u64(u, 0);
            hi = vgetq_lane_u64(u, 1);
        };
        uint64_t l0, h0, l1, h1, l2, h2, l3, h3, l4, h4, l5, h5, l6, h6, l7, h7;
        extract_u64(v[0], l0, h0); extract_u64(v[1], l1, h1);
        extract_u64(v[2], l2, h2); extract_u64(v[3], l3, h3);
        extract_u64(v[4], l4, h4); extract_u64(v[5], l5, h5);
        extract_u64(v[6], l6, h6); extract_u64(v[7], l7, h7);

        const int32_t g0 = sum4_same_type(wp + kTypeOff[0],  l0) + sum4_same_type(wp + kTypeOff[1],  h0);
        const int32_t g1 = sum4_same_type(wp + kTypeOff[2],  l1) + sum4_same_type(wp + kTypeOff[3],  h1);
        const int32_t g2 = sum4_same_type(wp + kTypeOff[4],  l2) + sum4_same_type(wp + kTypeOff[4],  h2);
        const int32_t g3 = sum4_same_type(wp + kTypeOff[5],  l3) + sum4_same_type(wp + kTypeOff[6],  h3);
        const int32_t g4 = sum4_same_type(wp + kTypeOff[7],  l4) + sum4_same_type(wp + kTypeOff[8],  h4);
        const int32_t g5 = sum4_same_type(wp + kTypeOff[9],  l5) + sum4_split22(wp + kTypeOff[10], wp + kTypeOff[11], h5);
        const int32_t g6 = sum4_same_type(wp + kTypeOff[12], l6) + sum4_same_type(wp + kTypeOff[13], h6);
        const int32_t g7 = sum4_same_type(wp + kTypeOff[14], l7) + sum4_same_type(wp + kTypeOff[15], h7);

        int32_t total_q3 = tab.linear_bias + ((g0 + g1) + (g2 + g3)) + ((g4 + g5) + (g6 + g7));
        if (use_nl_head_ && tab.nl_enabled) {
            int32x4_t vg0 = vdupq_n_s32(g0);
            vg0 = vsetq_lane_s32(g1, vg0, 1);
            vg0 = vsetq_lane_s32(g2, vg0, 2);
            vg0 = vsetq_lane_s32(g3, vg0, 3);
            int32x4_t vg1 = vdupq_n_s32(g4);
            vg1 = vsetq_lane_s32(g5, vg1, 1);
            vg1 = vsetq_lane_s32(g6, vg1, 2);
            vg1 = vsetq_lane_s32(g7, vg1, 3);
            total_q3 += eval_nl_head_neon(tab, vg0, vg1);
        }
        return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
    }

    inline EvalOutput eval_full_with_sigma_regs(int ply, const uint16x8_t v[kNumNeonRegs]) const noexcept {
        const auto& tab = weights_->stages[static_cast<size_t>(stage_for_ply(ply))];
        const int16_t* __restrict wp = tab.w;

        auto extract_u64 = [](uint16x8_t r, uint64_t& lo, uint64_t& hi) noexcept {
            const uint64x2_t u = vreinterpretq_u64_u16(r);
            lo = vgetq_lane_u64(u, 0);
            hi = vgetq_lane_u64(u, 1);
        };
        uint64_t l0, h0, l1, h1, l2, h2, l3, h3, l4, h4, l5, h5, l6, h6, l7, h7;
        extract_u64(v[0], l0, h0); extract_u64(v[1], l1, h1);
        extract_u64(v[2], l2, h2); extract_u64(v[3], l3, h3);
        extract_u64(v[4], l4, h4); extract_u64(v[5], l5, h5);
        extract_u64(v[6], l6, h6); extract_u64(v[7], l7, h7);

        const int32_t g0 = sum4_same_type(wp + kTypeOff[0],  l0) + sum4_same_type(wp + kTypeOff[1],  h0);
        const int32_t g1 = sum4_same_type(wp + kTypeOff[2],  l1) + sum4_same_type(wp + kTypeOff[3],  h1);
        const int32_t g2 = sum4_same_type(wp + kTypeOff[4],  l2) + sum4_same_type(wp + kTypeOff[4],  h2);
        const int32_t g3 = sum4_same_type(wp + kTypeOff[5],  l3) + sum4_same_type(wp + kTypeOff[6],  h3);
        const int32_t g4 = sum4_same_type(wp + kTypeOff[7],  l4) + sum4_same_type(wp + kTypeOff[8],  h4);
        const int32_t g5 = sum4_same_type(wp + kTypeOff[9],  l5) + sum4_split22(wp + kTypeOff[10], wp + kTypeOff[11], h5);
        const int32_t g6 = sum4_same_type(wp + kTypeOff[12], l6) + sum4_same_type(wp + kTypeOff[13], h6);
        const int32_t g7 = sum4_same_type(wp + kTypeOff[14], l7) + sum4_same_type(wp + kTypeOff[15], h7);

        int32_t total_q3 = tab.linear_bias + ((g0 + g1) + (g2 + g3)) + ((g4 + g5) + (g6 + g7));
        if (use_nl_head_ && tab.nl_enabled) {
            int32x4_t vg0 = vdupq_n_s32(g0);
            vg0 = vsetq_lane_s32(g1, vg0, 1);
            vg0 = vsetq_lane_s32(g2, vg0, 2);
            vg0 = vsetq_lane_s32(g3, vg0, 3);
            int32x4_t vg1 = vdupq_n_s32(g4);
            vg1 = vsetq_lane_s32(g5, vg1, 1);
            vg1 = vsetq_lane_s32(g6, vg1, 2);
            vg1 = vsetq_lane_s32(g7, vg1, 3);
            total_q3 += eval_nl_head_neon(tab, vg0, vg1);
        }
        const int16_t sc = static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));

        uint16_t sig = 0u;
        if (use_sigma_) {
            const uint8_t* __restrict vp = tab.var;
            const uint32_t var_sum =
                sum4_u8_same_type(vp + kVarOff_T00, l0) +
                sum4_u8_same_type(vp + kVarOff_T01, h0) +
                sum4_u8_same_type(vp + kVarOff_T02, l1) +
                sum4_u8_same_type(vp + kVarOff_T06, h3) +
                sum4_u8_same_type(vp + kVarOff_T07, l4) +
                sum4_u8_same_type(vp + kVarOff_T08, h4) +
                sum4_u8_same_type(vp + kVarOff_T09, l5) +
                sum2_u8_low(vp + kVarOff_T10, h5);
            if (var_sum > 0u) {
                const uint32_t lut_i = std::clamp<uint32_t>((var_sum + 4u) >> 3, 1u, 255u);
                sig = p2core_sqrt_lut()[lut_i];
            }
        }
        return EvalOutput{sc, sig};
    }
#endif

    // L1-resident 8 -> 8 (SCReLU) -> 1 residual head (bit-exact NEON & scalar).
    static inline int32_t eval_nl_head(const StageTable& tab, const int32_t g[kNumGroups]) noexcept {
        alignas(16) int16_t x[kNumGroups];
        for (int k = 0; k < kNumGroups; ++k) {
            x[k] = static_cast<int16_t>(std::clamp<int32_t>(asr32<7>(g[k] + 64), -255, 255));
        }
#if defined(__ARM_NEON) || defined(__aarch64__)
        const int16x8_t vx = vld1q_s16(x);
        int32_t nl_q3 = 0;
        for (int j = 0; j < kNlHidden; ++j) {
            const int16x8_t vw = vld1q_s16(tab.nl_w1[j]);
            int32x4_t prod = vmull_s16(vget_low_s16(vw), vget_low_s16(vx));
            prod           = vmlal_high_s16(prod, vw, vx);
            const int32_t z = tab.nl_b1[j] + vaddvq_s32(prod);
            const int32_t a = std::clamp<int32_t>(asr32<8>(z), 0, 127);
            const int32_t s = (a * a) >> 3;
            nl_q3 += static_cast<int32_t>(tab.nl_w2[j]) * s;
        }
        return asr32<4>(nl_q3 + 8);
#else
        int32_t nl_q3 = 0;
        for (int j = 0; j < kNlHidden; ++j) {
            int32_t z = tab.nl_b1[j];
            for (int k = 0; k < kNumGroups; ++k) {
                z += static_cast<int32_t>(tab.nl_w1[j][k]) * static_cast<int32_t>(x[k]);
            }
            const int32_t a = std::clamp<int32_t>(asr32<8>(z), 0, 127);
            const int32_t s = (a * a) >> 3;
            nl_q3 += static_cast<int32_t>(tab.nl_w2[j]) * s;
        }
        return asr32<4>(nl_q3 + 8);
#endif
    }

    inline int16_t eval_score_from_eff(int ply, const uint16_t eff[kNumPatterns]) const noexcept {
        const auto& tab = weights_->stages[static_cast<size_t>(stage_for_ply(ply))];
        const int16_t*  wp = tab.w;
        const uint32_t* wo = tables().w_off.data();

        if (!use_nl_head_ || !tab.nl_enabled) {
            if constexpr (kPrefetchDist > 0) {
                for (int p = 0; p < kPrefetchDist * 4 && p < kNumPatterns; ++p) {
                    __builtin_prefetch(wp + wo[p] + eff[p], 0, kPrefetchLoc);
                }
            }
            int32_t s0 = tab.linear_bias, s1 = 0, s2 = 0, s3 = 0;
            for (int p = 0; p < kNumPatterns; p += 4) {
                if constexpr (kPrefetchDist > 0) {
                    const int pf = p + kPrefetchDist * 4;
                    if (pf < kNumPatterns) {
                        __builtin_prefetch(wp + wo[pf + 0] + eff[pf + 0], 0, kPrefetchLoc);
                        __builtin_prefetch(wp + wo[pf + 1] + eff[pf + 1], 0, kPrefetchLoc);
                        __builtin_prefetch(wp + wo[pf + 2] + eff[pf + 2], 0, kPrefetchLoc);
                        __builtin_prefetch(wp + wo[pf + 3] + eff[pf + 3], 0, kPrefetchLoc);
                    }
                }
                s0 += static_cast<int32_t>(wp[wo[p + 0] + eff[p + 0]]);
                s1 += static_cast<int32_t>(wp[wo[p + 1] + eff[p + 1]]);
                s2 += static_cast<int32_t>(wp[wo[p + 2] + eff[p + 2]]);
                s3 += static_cast<int32_t>(wp[wo[p + 3] + eff[p + 3]]);
            }
            const int32_t total_q3 = (s0 + s1) + (s2 + s3);
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        }

        if constexpr (kPrefetchDist > 0) {
            for (int grp = 0; grp < kPrefetchDist && grp < kNumGroups; ++grp) {
                const int pb = grp * kGroupSize;
                for (int k = 0; k < kGroupSize; ++k) {
                    __builtin_prefetch(wp + wo[pb + k] + eff[pb + k], 0, kPrefetchLoc);
                }
            }
        }

        int32_t g[kNumGroups];
        int32_t lin_q3 = tab.linear_bias;
        for (int grp = 0; grp < kNumGroups; ++grp) {
            if constexpr (kPrefetchDist > 0) {
                const int pf_grp = grp + kPrefetchDist;
                if (pf_grp < kNumGroups) {
                    const int pb = pf_grp * kGroupSize;
                    for (int k = 0; k < kGroupSize; ++k) {
                        __builtin_prefetch(wp + wo[pb + k] + eff[pb + k], 0, kPrefetchLoc);
                    }
                }
            }
            const int base = grp * kGroupSize;
            const int32_t gs =
                (static_cast<int32_t>(wp[wo[base + 0] + eff[base + 0]]) +
                 static_cast<int32_t>(wp[wo[base + 1] + eff[base + 1]])) +
                (static_cast<int32_t>(wp[wo[base + 2] + eff[base + 2]]) +
                 static_cast<int32_t>(wp[wo[base + 3] + eff[base + 3]])) +
                (static_cast<int32_t>(wp[wo[base + 4] + eff[base + 4]]) +
                 static_cast<int32_t>(wp[wo[base + 5] + eff[base + 5]])) +
                (static_cast<int32_t>(wp[wo[base + 6] + eff[base + 6]]) +
                 static_cast<int32_t>(wp[wo[base + 7] + eff[base + 7]]));
            g[grp] = gs;
            lin_q3 += gs;
        }

        const int32_t total_q3 = lin_q3 + eval_nl_head(tab, g);
        return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
    }

    inline EvalOutput eval_full_with_sigma(int ply, const uint16_t eff[kNumPatterns]) const noexcept {
        const int16_t sc = eval_score_from_eff(ply, eff);
        uint16_t sig = 0u;
        if (use_sigma_) {
            const auto& tab = weights_->stages[static_cast<size_t>(stage_for_ply(ply))];
            const uint8_t*  vp  = tab.var;
            const auto&     tbl = tables();
            uint32_t var_sum = 0u;
            for (int i = 0; i < kVarInsts; ++i) {
                const uint8_t p = tbl.var_pat_idx[static_cast<size_t>(i)];
                var_sum += static_cast<uint32_t>(vp[tbl.var_off[static_cast<size_t>(i)] + eff[p]]);
            }
            if (var_sum > 0u) {
                const uint32_t lut_i = std::clamp<uint32_t>((var_sum + 4u) >> 3, 1u, 255u);
                sig = p2core_sqrt_lut()[lut_i];
            }
        }
        return EvalOutput{sc, sig};
    }

    static PatternTables build_tables() noexcept {
        struct BaseDef {
            uint8_t num_cells;
            uint8_t group_id;
            uint8_t has_var;
            uint8_t cells[10];
        };
        auto c = [](int r, int col) constexpr -> uint8_t {
            return static_cast<uint8_t>(r * 8 + col);
        };

        // 16 pattern types ordered strictly by spatial group (8 groups x 8 instances = 64):
        const std::array<BaseDef, kNumTypes> bases = {{
            // Group 0 (8 inst): Edge+2X (4) + Edge+2C (4)
            {10, 0, 1, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,1),c(1,6)}},
            {10, 0, 1, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,2),c(1,5)}},
            // Group 1 (8 inst): Corner3x3 (4) + Corner3x3+Diag (4)
            { 9, 1, 1, {c(0,0),c(0,1),c(0,2),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(2,2),0}},
            {10, 1, 0, {c(0,0),c(0,1),c(0,2),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(2,2),c(3,3)}},
            // Group 2 (8 inst): Corner2x5 (8)
            {10, 2, 0, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(1,0),c(1,1),c(1,2),c(1,3),c(1,4)}},
            // Group 3 (8 inst): Corner10_tri (4) + Inner3x3 (4)
            {10, 3, 0, {c(0,0),c(0,1),c(0,2),c(0,3),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(3,0)}},
            { 9, 3, 1, {c(1,1),c(1,2),c(1,3),c(2,1),c(2,2),c(2,3),c(3,1),c(3,2),c(3,3),0}},
            // Group 4 (8 inst): Line2 (4) + Line3 (4)
            { 8, 4, 1, {c(1,0),c(1,1),c(1,2),c(1,3),c(1,4),c(1,5),c(1,6),c(1,7),0,0}},
            { 8, 4, 1, {c(2,0),c(2,1),c(2,2),c(2,3),c(2,4),c(2,5),c(2,6),c(2,7),0,0}},
            // Group 5 (8 inst): Line4 (4) + Diag8 (2) + Center2x4 (2)
            { 8, 5, 1, {c(3,0),c(3,1),c(3,2),c(3,3),c(3,4),c(3,5),c(3,6),c(3,7),0,0}},
            { 8, 5, 1, {c(0,0),c(1,1),c(2,2),c(3,3),c(4,4),c(5,5),c(6,6),c(7,7),0,0}},
            { 8, 5, 0, {c(2,3),c(2,4),c(3,3),c(3,4),c(4,3),c(4,4),c(5,3),c(5,4),0,0}},
            // Group 6 (8 inst): Diag7 (4) + Diag6 (4)
            { 7, 6, 0, {c(0,1),c(1,2),c(2,3),c(3,4),c(4,5),c(5,6),c(6,7),0,0,0}},
            { 6, 6, 0, {c(0,2),c(1,3),c(2,4),c(3,5),c(4,6),c(5,7),0,0,0,0}},
            // Group 7 (8 inst): Diag5 (4) + Diag4 (4)
            { 5, 7, 0, {c(0,3),c(1,4),c(2,5),c(3,6),c(4,7),0,0,0,0,0}},
            { 4, 7, 0, {c(0,4),c(1,5),c(2,6),c(3,7),0,0,0,0,0,0}}
        }};

        uint32_t pow3_arr[11];
        pow3_arr[0] = 1;
        for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;

        PatternTables tbl{};
        int pat_idx    = 0;
        int var_idx    = 0;
        uint32_t w_cur = 0;
        uint32_t v_cur = 0;

        for (int tid = 0; tid < kNumTypes; ++tid) {
            const auto& bd    = bases[static_cast<size_t>(tid)];
            const int k       = bd.num_cells;
            const uint32_t sc = pow3_arr[k];

            auto& tinfo = tbl.types[static_cast<size_t>(tid)];
            tinfo.num_cells   = bd.num_cells;
            tinfo.group_id    = bd.group_id;
            tinfo.has_var     = bd.has_var;
            tinfo.state_count = sc;
            tinfo.w_offset    = w_cur;
            tinfo.var_offset  = bd.has_var ? v_cur : 0u;
            if (w_cur != kTypeOff[tid]) std::abort();

            uint64_t base_mask = 0ULL;
            for (int i = 0; i < k; ++i) base_mask |= (1ULL << bd.cells[i]);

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
                    if (sm == m) { dup = true; break; }
                }
                if (!dup) {
                    seen_masks.push_back(m);
                    auto& ps       = tbl.pats[static_cast<size_t>(pat_idx)];
                    ps.type_id     = static_cast<uint8_t>(tid);
                    ps.group_id    = bd.group_id;
                    ps.num_cells   = bd.num_cells;
                    ps.has_var     = bd.has_var;
                    ps.state_count = sc;
                    ps.max_idx     = sc - 1u;
                    ps.empty_idx   = (sc - 1u) / 2u;
                    ps.w_offset    = w_cur;
                    ps.var_offset  = bd.has_var ? v_cur : 0u;
                    tbl.max_idx_arr[static_cast<size_t>(pat_idx)] = static_cast<uint16_t>(sc - 1u);
                    tbl.w_off[static_cast<size_t>(pat_idx)]       = w_cur;
                    if (bd.has_var) {
                        tbl.var_pat_idx[static_cast<size_t>(var_idx)] = static_cast<uint8_t>(pat_idx);
                        tbl.var_off[static_cast<size_t>(var_idx)]     = v_cur;
                        ++var_idx;
                    }
                    for (int i = 0; i < k; ++i) {
                        ps.cells[i] = transformed[i];
                        const uint8_t sq   = transformed[i];
                        const uint8_t cidx = tbl.sq_count[sq]++;
                        if (cidx >= kMaxSqPats) std::abort();
                        tbl.sq_updates[sq][cidx] = SqPatUpdate{
                            static_cast<uint16_t>(pow3_arr[i]),
                            static_cast<uint8_t>(pat_idx)
                        };
                        tbl.delta_pow3[sq][static_cast<size_t>(pat_idx)]    = static_cast<uint16_t>(pow3_arr[i]);
                        tbl.delta_pow3_x2[sq][static_cast<size_t>(pat_idx)] = static_cast<uint16_t>(pow3_arr[i] << 1);
                    }
                    ++pat_idx;
                }
            }

            w_cur += sc;
            if (bd.has_var) v_cur += sc;
        }

        if (pat_idx != kNumPatterns || var_idx != kVarInsts ||
            w_cur != static_cast<uint32_t>(kTotalStates) ||
            v_cur != static_cast<uint32_t>(kVarStates)) {
            std::abort();
        }
        return tbl;
    }

    std::shared_ptr<const Weights> weights_;
    bool use_nl_head_ = true;
    bool use_sigma_   = true;
    alignas(16) uint16_t idx_[kNumPatterns]{};
    uint8_t stm_ = 0u;
};

} // namespace p2c::eval
