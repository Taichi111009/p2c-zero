#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/types.hpp"
#include "eval/eval_common.hpp"

namespace p2c::eval {

namespace egmo_detail {

struct alignas(64) Pow3ByteLuts {
    uint16_t fwd[256]{};
    uint16_t rev[256]{};
};

constexpr Pow3ByteLuts make_pow3_byte_luts() noexcept {
    Pow3ByteLuts t{};
    constexpr uint16_t p3[8] = {1u, 3u, 9u, 27u, 81u, 243u, 729u, 2187u};
    for (int m = 0; m < 256; ++m) {
        uint16_t vf = 0, vr = 0;
        for (int i = 0; i < 8; ++i) {
            if ((m >> i) & 1) {
                vf = static_cast<uint16_t>(vf + p3[i]);
                vr = static_cast<uint16_t>(vr + p3[7 - i]);
            }
        }
        t.fwd[m] = vf;
        t.rev[m] = vr;
    }
    return t;
}

inline constexpr Pow3ByteLuts kPow3ByteLuts = make_pow3_byte_luts();

} // namespace egmo_detail

// -----------------------------------------------------------------------------
// EndgameMoEval (v1: P2CEGMO 358.8 KiB | v2: EGMO2 410.1 KiB w/ NEON 0-unmake delta)
//   - v1 (backward compat): 4-type 14-pattern (91,854 states) x 2 parities, int16_t
//   - v2 (EGMO2): 6-type 22-pattern (Edge+2X, Corner3x3, Diag8, Line2, Line3, Line4)
//       * 104,976 states/stage x 4 stages (Band A <= 18e / Band B >= 19e x parity)
//       * int8_t weights (scale = 12 units/disc -> +-10.58 discs/pat), 410.1 KiB total
//       * 3-Q (24-lane) NEON 0-unmake D1State + delta_pow3 (~15-25 ns/child)
// -----------------------------------------------------------------------------
class EndgameMoEval {
public:
    // --- v1 constants ---
    static constexpr int kNumTypes    = 4;
    static constexpr int kNumPatterns = 14;
    static constexpr int kNumStates   = 91854; // 59049 + 19683 + 6561 + 6561
    static constexpr int kNumParities = 2;

    // --- v2 constants ---
    static constexpr int kV2NumTypes    = 6;
    static constexpr int kV2NumPatterns = 22;
    static constexpr int kV2PaddedLanes = 24;     // 3 x uint16x8_t NEON registers
    static constexpr int kV2NumStates   = 104976; // 59049 + 19683 + 4 * 6561
    static constexpr int kV2NumStages   = 4;      // (empties >= 19 ? 2 : 0) | (empties & 1)
    static constexpr int kV2Scale       = 12;     // 12 units per disc (SCORE_UNIT = 128)

    // --- v3 constants (EGMO3: 4-type 14-pattern, 2-Q NEON tree-incremental) ---
    static constexpr int kV3NumTypes    = 4;
    static constexpr int kV3NumPatterns = 14;
    static constexpr int kV3PaddedLanes = 16;     // 2 x uint16x8_t NEON registers (lanes 14..15 = 0)
    static constexpr int kV3NumStates   = 91854;  // 59049 + 19683 + 6561 + 6561 (46,494 D4 canonical)
    static constexpr int kV3Scale       = 8;      // 8 units per disc (SCORE_UNIT = 128 -> * 16)

    static constexpr std::array<uint32_t, kV3NumPatterns> kV3PatOff = {
        0u, 0u, 0u, 0u,
        59049u, 59049u, 59049u, 59049u,
        78732u, 78732u,
        85293u, 85293u, 85293u, 85293u
    };
    static constexpr std::array<uint32_t, kV2NumPatterns> kV2PatOff = {
        0u, 0u, 0u, 0u,
        59049u, 59049u, 59049u, 59049u,
        78732u, 78732u,
        85293u, 85293u, 85293u, 85293u,
        91854u, 91854u, 91854u, 91854u,
        98415u, 98415u, 98415u, 98415u
    };

    struct alignas(8) EgMoHeader {
        char     magic[8];        // "P2CEGMO\0" (v1), "EGMO2\0\0\0" (v2), or "EGMO3\0\0\0" (v3)
        uint32_t version;         // 1, 2, or 3
        uint32_t num_states;      // 91854 (v1/v3) or 104976 (v2)
        uint64_t payload_bytes;
        uint64_t checksum_fnv1a64;
    };
    static_assert(sizeof(EgMoHeader) == 32, "EgMoHeader must be 32 bytes");

    struct PatSpec {
        uint8_t  type_id      = 0;
        uint8_t  num_cells    = 0;
        uint32_t max_idx      = 0;
        uint32_t state_count  = 0;
        uint32_t table_offset = 0;
        uint8_t  cells[10]{};
    };

    struct MoTables {
        std::array<PatSpec, kNumPatterns> pats{};
        std::array<uint32_t, kNumStates>  canon_map{};
    };

    struct alignas(64) V2Tables {
        std::array<PatSpec, kV2NumPatterns>                 pats{};
        std::array<uint32_t, kV2NumStates>                  canon_map{};
        alignas(64) std::array<std::array<uint16_t, kV2PaddedLanes>, 64> delta_pow3{};
        alignas(16) std::array<uint16_t, kV2PaddedLanes>    max_idx_pad{};
        alignas(16) std::array<uint32_t, kV2PaddedLanes>    pat_offset{};
    };

    struct alignas(16) D1State {
        alignas(16) uint16_t base[kV2PaddedLanes]{};
    };

    struct alignas(64) V3Tables {
        alignas(64) std::array<std::array<uint16_t, kV3PaddedLanes>, 64> delta_pow3{};
        alignas(64) std::array<std::array<uint16_t, kV3PaddedLanes>, 65> delta_pow3_x2{}; // row 64 is all-zero sentinel
        alignas(16) std::array<uint16_t, kV3PaddedLanes>                 max_idx_pad{};
        alignas(16) std::array<uint32_t, kV3PaddedLanes>                 pat_offset{};
        std::array<PatSpec, kV3NumPatterns>                              pats{};
        std::array<uint32_t, kV3NumStates>                               canon_map{};
    };

    struct alignas(16) MoState3 {
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t lo;
        uint16x8_t hi;
#else
        alignas(16) uint16_t idx[kV3PaddedLanes]{};
#endif
    };

    static const MoTables& tables() {
        static const MoTables tbl = build_tables();
        return tbl;
    }

    static const V2Tables& tables_v2() {
        static const V2Tables tbl = build_tables_v2();
        return tbl;
    }

    __attribute__((always_inline)) static inline const V3Tables& tables_v3() noexcept {
        return kTablesV3;
    }

    // v1 storage (preserved for full backward compatibility)
    alignas(64) int16_t weights[kNumParities][kNumStates]{};
    int32_t bias[kNumParities]{};

    // v2 storage (410.1 KiB total, 205.0 KiB active band)
    int version = 1;
    HugePageBuffer<int8_t> weights_v2{};
    int32_t bias_v2[kV2NumStages]{};

    // v3 storage (EGMO3: 89.70 KiB for 1-stage, 179.40 KiB for 2-parity)
    int num_stages_v3 = 1; // 1 or 2
    HugePageBuffer<int8_t> weights_v3{};
    int32_t bias_v3[2]{};  // parity-specific bias in Q8 (8 units/disc)

    bool loaded = false;

    EndgameMoEval() = default;

    void init_v2() {
        version = 2;
        weights_v2.assign(static_cast<size_t>(kV2NumStages) * static_cast<size_t>(kV2NumStates), int8_t{0});
        for (int s = 0; s < kV2NumStages; ++s) {
            bias_v2[s] = 0;
        }
    }

    bool is_v2() const noexcept {
        return version == 2 &&
               weights_v2.size() == static_cast<size_t>(kV2NumStages) * static_cast<size_t>(kV2NumStates);
    }

    void init_v3(int num_stages = 1) {
        version = 3;
        num_stages_v3 = (num_stages == 2) ? 2 : 1;
        weights_v3.assign(static_cast<size_t>(num_stages_v3) * static_cast<size_t>(kV3NumStates), int8_t{0});
        bias_v3[0] = 0;
        bias_v3[1] = 0;
    }

    bool is_v3() const noexcept {
        return version == 3 &&
               (num_stages_v3 == 1 || num_stages_v3 == 2) &&
               weights_v3.size() == static_cast<size_t>(num_stages_v3) * static_cast<size_t>(kV3NumStates);
    }

    static constexpr int v2_stage(int empties) noexcept {
        return ((empties >= 19) ? 2 : 0) | (empties & 1);
    }

    static int32_t v2_to_score_unit(int32_t raw_sum_q12) noexcept {
        // Exact odd-symmetric conversion from kV2Scale (=12) to SCORE_UNIT (=128): 128/12 = 32/3.
        return std::clamp<int32_t>((raw_sum_q12 * 32) / 3, -SCORE_MAX, SCORE_MAX);
    }

    // Fast NEON board -> 64 trits (0 = P, 1 = empty, 2 = O)
    static void board_to_trits(uint64_t P, uint64_t O, uint8_t trits[64]) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        alignas(16) static constexpr uint8_t kBitMask[16] = {
            1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128
        };
        alignas(16) static constexpr uint8_t kShuffleIdx[4][16] = {
            {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1},
            {2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3},
            {4,4,4,4,4,4,4,4, 5,5,5,5,5,5,5,5},
            {6,6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7}
        };
        const uint8x16_t p_bytes = vreinterpretq_u8_u64(vdupq_n_u64(P));
        const uint8x16_t o_bytes = vreinterpretq_u8_u64(vdupq_n_u64(O));
        const uint8x16_t ones    = vdupq_n_u8(1);
        const uint8x16_t mask    = vld1q_u8(kBitMask);

        for (int k = 0; k < 4; ++k) {
            const uint8x16_t sh    = vld1q_u8(kShuffleIdx[k]);
            const uint8x16_t pd    = vqtbl1q_u8(p_bytes, sh);
            const uint8x16_t od    = vqtbl1q_u8(o_bytes, sh);
            const uint8x16_t p_tst = vtstq_u8(pd, mask);
            const uint8x16_t o_tst = vtstq_u8(od, mask);
            // 1 - o_tst + p_tst mod 256: O->2, Empty->1, P->0
            const uint8x16_t res   = vaddq_u8(vsubq_u8(ones, o_tst), p_tst);
            vst1q_u8(trits + k * 16, res);
        }
#else
        for (int sq = 0; sq < 64; ++sq) {
            const uint64_t bit = 1ULL << sq;
            trits[sq] = (O & bit) ? 2u : ((P & bit) ? 0u : 1u);
        }
#endif
    }

    static void compute_offsets(uint64_t P, uint64_t O, uint32_t out_off[kNumPatterns]) noexcept {
        const auto& tbl = tables();
        alignas(16) uint8_t trit[64];
        board_to_trits(P, O, trit);
        for (int p = 0; p < kNumPatterns; ++p) {
            const auto& ps = tbl.pats[p];
            uint32_t idx = 0;
            uint32_t mul = 1;
            for (int i = 0; i < ps.num_cells; ++i) {
                idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                mul *= 3u;
            }
            out_off[p] = ps.table_offset + idx;
        }
    }

    static void compute_indices_v2(uint64_t P, uint64_t O, uint16_t out_idx[kV2PaddedLanes]) noexcept {
        [[maybe_unused]] const auto& tbl = tables_v2();
        alignas(16) uint8_t trit[64];
        board_to_trits(P, O, trit);
        for (int p = 0; p < kV2NumPatterns; ++p) {
            const auto& ps = tbl.pats[static_cast<size_t>(p)];
            uint32_t idx = 0;
            uint32_t mul = 1;
            for (int i = 0; i < ps.num_cells; ++i) {
                idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                mul *= 3u;
            }
            out_idx[p] = static_cast<uint16_t>(idx);
        }
        out_idx[22] = 0u;
        out_idx[23] = 0u;
    }

    static void compute_offsets_v2(uint64_t P, uint64_t O, uint32_t out_off[kV2NumPatterns]) noexcept {
        [[maybe_unused]] const auto& tbl = tables_v2();
        alignas(16) uint16_t idx[kV2PaddedLanes];
        compute_indices_v2(P, O, idx);
        for (int p = 0; p < kV2NumPatterns; ++p) {
            out_off[p] = tbl.pat_offset[static_cast<size_t>(p)] + static_cast<uint32_t>(idx[p]);
        }
    }

    // Prepare parent D1State for 0-unmake child evaluation: st.base = idx(O, P)
    static void prepare_d1_state(uint64_t P, uint64_t O, D1State& st) noexcept {
        compute_indices_v2(O, P, st.base);
    }

    // Advance D1State by 1 move (sq, flipped) for 2-ply MO alpha-beta
    static void step_d1_state(const D1State& parent_st, int sq, uint64_t flipped,
                              D1State& child_st) noexcept {
        [[maybe_unused]] const auto& tbl = tables_v2();
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t f0 = vdupq_n_u16(0), f1 = vdupq_n_u16(0), f2 = vdupq_n_u16(0);
        uint64_t f = flipped;
        while (f) {
            const int fsq = bb::ctz(f);
            f &= (f - 1);
            const uint16_t* fp = tbl.delta_pow3[static_cast<size_t>(fsq)].data();
            f0 = vaddq_u16(f0, vld1q_u16(fp + 0));
            f1 = vaddq_u16(f1, vld1q_u16(fp + 8));
            f2 = vaddq_u16(f2, vld1q_u16(fp + 16));
        }
        const uint16_t* sp = tbl.delta_pow3[static_cast<size_t>(sq)].data();
        const uint16x8_t c0 = vaddq_u16(vld1q_u16(parent_st.base + 0),
                                        vaddq_u16(vld1q_u16(sp + 0),  vshlq_n_u16(f0, 1)));
        const uint16x8_t c1 = vaddq_u16(vld1q_u16(parent_st.base + 8),
                                        vaddq_u16(vld1q_u16(sp + 8),  vshlq_n_u16(f1, 1)));
        const uint16x8_t c2 = vaddq_u16(vld1q_u16(parent_st.base + 16),
                                        vaddq_u16(vld1q_u16(sp + 16), vshlq_n_u16(f2, 1)));
        const uint16_t* mp = tbl.max_idx_pad.data();
        vst1q_u16(child_st.base + 0,  vsubq_u16(vld1q_u16(mp + 0),  c0));
        vst1q_u16(child_st.base + 8,  vsubq_u16(vld1q_u16(mp + 8),  c1));
        vst1q_u16(child_st.base + 16, vsubq_u16(vld1q_u16(mp + 16), c2));
#else
        alignas(16) uint16_t c_idx[kV2PaddedLanes]{};
        compute_d1_eff_scalar(parent_st, sq, flipped, c_idx);
        for (int p = 0; p < kV2NumPatterns; ++p) {
            child_st.base[p] = static_cast<uint16_t>(tbl.max_idx_pad[static_cast<size_t>(p)] - c_idx[p]);
        }
        child_st.base[22] = 0u;
        child_st.base[23] = 0u;
#endif
    }

    // 3-Q NEON 0-unmake child evaluation (cP, cO perspective in SCORE_UNIT)
    int32_t evaluate_d1_child(const D1State& st, int sq, uint64_t flipped,
                              int child_empties) const noexcept {
        if (!is_v2()) {
            return 0;
        }
        [[maybe_unused]] const auto& tbl = tables_v2();
        const int stage = v2_stage(child_empties);
        const int8_t* w = weights_v2.data() + static_cast<size_t>(stage) * static_cast<size_t>(kV2NumStates);

        static_assert(kV2NumPatterns == 22, "Unrolled accumulator expects 22 patterns");
        int32_t s0 = bias_v2[stage], s1 = 0, s2 = 0, s3 = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t f0 = vdupq_n_u16(0), f1 = vdupq_n_u16(0), f2 = vdupq_n_u16(0);
        uint64_t f = flipped;
        while (f) {
            const int fsq = bb::ctz(f);
            f &= (f - 1);
            const uint16_t* fp = tbl.delta_pow3[static_cast<size_t>(fsq)].data();
            f0 = vaddq_u16(f0, vld1q_u16(fp + 0));
            f1 = vaddq_u16(f1, vld1q_u16(fp + 8));
            f2 = vaddq_u16(f2, vld1q_u16(fp + 16));
        }
        const uint16_t* sp = tbl.delta_pow3[static_cast<size_t>(sq)].data();
        const uint16x8_t e0 = vaddq_u16(vld1q_u16(st.base + 0),
                                        vaddq_u16(vld1q_u16(sp + 0),  vshlq_n_u16(f0, 1)));
        const uint16x8_t e1 = vaddq_u16(vld1q_u16(st.base + 8),
                                        vaddq_u16(vld1q_u16(sp + 8),  vshlq_n_u16(f1, 1)));
        const uint16x8_t e2 = vaddq_u16(vld1q_u16(st.base + 16),
                                        vaddq_u16(vld1q_u16(sp + 16), vshlq_n_u16(f2, 1)));
        const uint64x2_t q0 = vreinterpretq_u64_u16(e0);
        const uint64x2_t q1 = vreinterpretq_u64_u16(e1);
        const uint64x2_t q2 = vreinterpretq_u64_u16(e2);
        const uint64_t u00 = vgetq_lane_u64(q0, 0);
        const uint64_t u01 = vgetq_lane_u64(q0, 1);
        const uint64_t u10 = vgetq_lane_u64(q1, 0);
        const uint64_t u11 = vgetq_lane_u64(q1, 1);
        const uint64_t u20 = vgetq_lane_u64(q2, 0);
        const uint64_t u21 = vgetq_lane_u64(q2, 1);

        const int8_t* w0 = w + kV2PatOff[0];
        const int8_t* w1 = w + kV2PatOff[4];
        const int8_t* w2 = w + kV2PatOff[8];
        const int8_t* w3 = w + kV2PatOff[10];
        const int8_t* w4 = w + kV2PatOff[14];
        const int8_t* w5 = w + kV2PatOff[18];

        s0 += static_cast<int32_t>(w0[static_cast<uint16_t>(u00)]);
        s1 += static_cast<int32_t>(w0[static_cast<uint16_t>(u00 >> 16)]);
        s2 += static_cast<int32_t>(w0[static_cast<uint16_t>(u00 >> 32)]);
        s3 += static_cast<int32_t>(w0[static_cast<uint16_t>(u00 >> 48)]);

        s0 += static_cast<int32_t>(w1[static_cast<uint16_t>(u01)]);
        s1 += static_cast<int32_t>(w1[static_cast<uint16_t>(u01 >> 16)]);
        s2 += static_cast<int32_t>(w1[static_cast<uint16_t>(u01 >> 32)]);
        s3 += static_cast<int32_t>(w1[static_cast<uint16_t>(u01 >> 48)]);

        s0 += static_cast<int32_t>(w2[static_cast<uint16_t>(u10)]);
        s1 += static_cast<int32_t>(w2[static_cast<uint16_t>(u10 >> 16)]);
        s2 += static_cast<int32_t>(w3[static_cast<uint16_t>(u10 >> 32)]);
        s3 += static_cast<int32_t>(w3[static_cast<uint16_t>(u10 >> 48)]);

        s0 += static_cast<int32_t>(w3[static_cast<uint16_t>(u11)]);
        s1 += static_cast<int32_t>(w3[static_cast<uint16_t>(u11 >> 16)]);
        s2 += static_cast<int32_t>(w4[static_cast<uint16_t>(u11 >> 32)]);
        s3 += static_cast<int32_t>(w4[static_cast<uint16_t>(u11 >> 48)]);

        s0 += static_cast<int32_t>(w4[static_cast<uint16_t>(u20)]);
        s1 += static_cast<int32_t>(w4[static_cast<uint16_t>(u20 >> 16)]);
        s2 += static_cast<int32_t>(w5[static_cast<uint16_t>(u20 >> 32)]);
        s3 += static_cast<int32_t>(w5[static_cast<uint16_t>(u20 >> 48)]);

        s0 += static_cast<int32_t>(w5[static_cast<uint16_t>(u21)]);
        s1 += static_cast<int32_t>(w5[static_cast<uint16_t>(u21 >> 16)]);
#else
        alignas(16) uint16_t eff[kV2PaddedLanes];
        compute_d1_eff_scalar(st, sq, flipped, eff);
        for (int p = 0; p < 20; p += 4) {
            s0 += static_cast<int32_t>(w[kV2PatOff[p + 0] + eff[p + 0]]);
            s1 += static_cast<int32_t>(w[kV2PatOff[p + 1] + eff[p + 1]]);
            s2 += static_cast<int32_t>(w[kV2PatOff[p + 2] + eff[p + 2]]);
            s3 += static_cast<int32_t>(w[kV2PatOff[p + 3] + eff[p + 3]]);
        }
        s0 += static_cast<int32_t>(w[kV2PatOff[20] + eff[20]]);
        s1 += static_cast<int32_t>(w[kV2PatOff[21] + eff[21]]);
#endif
        return v2_to_score_unit(s0 + s1 + s2 + s3);
    }

    __attribute__((always_inline))
    static inline void compute_v3_packs(uint64_t P, uint64_t O,
                                        uint64_t& lo0, uint64_t& lo1,
                                        uint64_t& hi0, uint64_t& hi1) noexcept {
        constexpr uint64_t kCol0  = 0x0101010101010101ULL;
        constexpr uint64_t kColM  = 0x0102040810204080ULL;
        constexpr uint64_t kDiag0 = 0x8040201008040201ULL;
        constexpr uint64_t kDiag1 = 0x0102040810204080ULL;
        const auto* fwd = egmo_detail::kPow3ByteLuts.fwd;
        const auto* rev = egmo_detail::kPow3ByteLuts.rev;

        const uint8_t r0p = static_cast<uint8_t>(P);
        const uint8_t r0o = static_cast<uint8_t>(O);
        const uint8_t r1p = static_cast<uint8_t>(P >> 8);
        const uint8_t r1o = static_cast<uint8_t>(O >> 8);
        const uint8_t r6p = static_cast<uint8_t>(P >> 48);
        const uint8_t r6o = static_cast<uint8_t>(O >> 48);
        const uint8_t r7p = static_cast<uint8_t>(P >> 56);
        const uint8_t r7o = static_cast<uint8_t>(O >> 56);

        const uint8_t c0p = static_cast<uint8_t>(((P & kCol0) * kColM) >> 56);
        const uint8_t c0o = static_cast<uint8_t>(((O & kCol0) * kColM) >> 56);
        const uint8_t c1p = static_cast<uint8_t>((((P >> 1) & kCol0) * kColM) >> 56);
        const uint8_t c1o = static_cast<uint8_t>((((O >> 1) & kCol0) * kColM) >> 56);
        const uint8_t c6p = static_cast<uint8_t>((((P >> 6) & kCol0) * kColM) >> 56);
        const uint8_t c6o = static_cast<uint8_t>((((O >> 6) & kCol0) * kColM) >> 56);
        const uint8_t c7p = static_cast<uint8_t>((((P >> 7) & kCol0) * kColM) >> 56);
        const uint8_t c7o = static_cast<uint8_t>((((O >> 7) & kCol0) * kColM) >> 56);

        const int32_t x9  = static_cast<int32_t>((O >> 9) & 1ULL)  - static_cast<int32_t>((P >> 9) & 1ULL);
        const int32_t x14 = static_cast<int32_t>((O >> 14) & 1ULL) - static_cast<int32_t>((P >> 14) & 1ULL);
        const int32_t x49 = static_cast<int32_t>((O >> 49) & 1ULL) - static_cast<int32_t>((P >> 49) & 1ULL);
        const int32_t x54 = static_cast<int32_t>((O >> 54) & 1ULL) - static_cast<int32_t>((P >> 54) & 1ULL);

        const uint64_t p0 = static_cast<uint64_t>(29524 + static_cast<int32_t>(fwd[r0o]) - static_cast<int32_t>(fwd[r0p]) + x9 * 6561 + x14 * 19683);
        const uint64_t p1 = static_cast<uint64_t>(29524 + static_cast<int32_t>(fwd[c7o]) - static_cast<int32_t>(fwd[c7p]) + x14 * 6561 + x54 * 19683);
        const uint64_t p2 = static_cast<uint64_t>(29524 + static_cast<int32_t>(rev[r7o]) - static_cast<int32_t>(rev[r7p]) + x54 * 6561 + x49 * 19683);
        const uint64_t p3 = static_cast<uint64_t>(29524 + static_cast<int32_t>(rev[c0o]) - static_cast<int32_t>(rev[c0p]) + x49 * 6561 + x9 * 19683);
        lo0 = p0 | (p1 << 16) | (p2 << 32) | (p3 << 48);

        const uint8_t r2_02p = static_cast<uint8_t>((P >> 16) & 7ULL);
        const uint8_t r2_02o = static_cast<uint8_t>((O >> 16) & 7ULL);
        const uint8_t c5_02p = static_cast<uint8_t>(((((P >> 5) & 0x010101ULL) * 0x010204ULL) >> 16) & 7ULL);
        const uint8_t c5_02o = static_cast<uint8_t>(((((O >> 5) & 0x010101ULL) * 0x010204ULL) >> 16) & 7ULL);
        const uint8_t r5_57p = static_cast<uint8_t>((P >> 45) & 7ULL);
        const uint8_t r5_57o = static_cast<uint8_t>((O >> 45) & 7ULL);
        const uint8_t c2_57p = static_cast<uint8_t>(((((P >> 42) & 0x010101ULL) * 0x040201ULL) >> 16) & 7ULL);
        const uint8_t c2_57o = static_cast<uint8_t>(((((O >> 42) & 0x010101ULL) * 0x040201ULL) >> 16) & 7ULL);

        const uint64_t p4 = static_cast<uint64_t>(9841 + (static_cast<int32_t>(fwd[r0o & 7u]) - static_cast<int32_t>(fwd[r0p & 7u]))
                                                       + 27 * (static_cast<int32_t>(fwd[r1o & 7u]) - static_cast<int32_t>(fwd[r1p & 7u]))
                                                       + 729 * (static_cast<int32_t>(fwd[r2_02o]) - static_cast<int32_t>(fwd[r2_02p])));
        const uint64_t p5 = static_cast<uint64_t>(9841 + (static_cast<int32_t>(fwd[c7o & 7u]) - static_cast<int32_t>(fwd[c7p & 7u]))
                                                       + 27 * (static_cast<int32_t>(fwd[c6o & 7u]) - static_cast<int32_t>(fwd[c6p & 7u]))
                                                       + 729 * (static_cast<int32_t>(fwd[c5_02o]) - static_cast<int32_t>(fwd[c5_02p])));
        const uint64_t p6 = static_cast<uint64_t>(9841 + (static_cast<int32_t>(rev[r7o & 0xE0u]) - static_cast<int32_t>(rev[r7p & 0xE0u]))
                                                       + 27 * (static_cast<int32_t>(rev[r6o & 0xE0u]) - static_cast<int32_t>(rev[r6p & 0xE0u]))
                                                       + 729 * (static_cast<int32_t>(rev[r5_57o << 5]) - static_cast<int32_t>(rev[r5_57p << 5])));
        const uint64_t p7 = static_cast<uint64_t>(9841 + (static_cast<int32_t>(rev[c0o & 0xE0u]) - static_cast<int32_t>(rev[c0p & 0xE0u]))
                                                       + 27 * (static_cast<int32_t>(rev[c1o & 0xE0u]) - static_cast<int32_t>(rev[c1p & 0xE0u]))
                                                       + 729 * (static_cast<int32_t>(fwd[c2_57o]) - static_cast<int32_t>(fwd[c2_57p])));
        lo1 = p4 | (p5 << 16) | (p6 << 32) | (p7 << 48);

        const uint8_t d0p = static_cast<uint8_t>(((P & kDiag0) * kCol0) >> 56);
        const uint8_t d0o = static_cast<uint8_t>(((O & kDiag0) * kCol0) >> 56);
        const uint8_t d1p = static_cast<uint8_t>(((P & kDiag1) * kCol0) >> 56);
        const uint8_t d1o = static_cast<uint8_t>(((O & kDiag1) * kCol0) >> 56);

        const uint64_t p8  = static_cast<uint64_t>(3280 + static_cast<int32_t>(fwd[d0o]) - static_cast<int32_t>(fwd[d0p]));
        const uint64_t p9  = static_cast<uint64_t>(3280 + static_cast<int32_t>(rev[d1o]) - static_cast<int32_t>(rev[d1p]));
        const uint64_t p10 = static_cast<uint64_t>(3280 + static_cast<int32_t>(fwd[r1o]) - static_cast<int32_t>(fwd[r1p]));
        const uint64_t p11 = static_cast<uint64_t>(3280 + static_cast<int32_t>(fwd[c6o]) - static_cast<int32_t>(fwd[c6p]));
        hi0 = p8 | (p9 << 16) | (p10 << 32) | (p11 << 48);

        const uint64_t p12 = static_cast<uint64_t>(3280 + static_cast<int32_t>(rev[r6o]) - static_cast<int32_t>(rev[r6p]));
        const uint64_t p13 = static_cast<uint64_t>(3280 + static_cast<int32_t>(rev[c1o]) - static_cast<int32_t>(rev[c1p]));
        hi1 = p12 | (p13 << 16);
    }

    // --- v3 (EGMO3) 2-Q NEON tree-incremental operations (Representation B: S = idx(P, O)) ---
    static void compute_indices_v3(uint64_t P, uint64_t O, uint16_t out_idx[kV3PaddedLanes]) noexcept {
        uint64_t lo0, lo1, hi0, hi1;
        compute_v3_packs(P, O, lo0, lo1, hi0, hi1);
        std::memcpy(out_idx + 0,  &lo0, 8);
        std::memcpy(out_idx + 4,  &lo1, 8);
        std::memcpy(out_idx + 8,  &hi0, 8);
        std::memcpy(out_idx + 12, &hi1, 8);
    }

    static void compute_offsets_v3(uint64_t P, uint64_t O, uint32_t out_off[kV3NumPatterns]) noexcept {
        const auto& tbl = tables_v3();
        alignas(32) uint16_t idx[kV3PaddedLanes];
        compute_indices_v3(P, O, idx);
        for (int p = 0; p < kV3NumPatterns; ++p) {
            out_off[p] = tbl.pat_offset[static_cast<size_t>(p)] + static_cast<uint32_t>(idx[p]);
        }
    }

    static MoState3 init_state_v3(uint64_t P, uint64_t O) noexcept {
        uint64_t lo0, lo1, hi0, hi1;
        compute_v3_packs(P, O, lo0, lo1, hi0, hi1);
#if defined(__ARM_NEON) || defined(__aarch64__)
        return MoState3{
            vreinterpretq_u16_u64(vcombine_u64(vcreate_u64(lo0), vcreate_u64(lo1))),
            vreinterpretq_u16_u64(vcombine_u64(vcreate_u64(hi0), vcreate_u64(hi1)))
        };
#else
        MoState3 st{};
        std::memcpy(st.idx + 0,  &lo0, 8);
        std::memcpy(st.idx + 4,  &lo1, 8);
        std::memcpy(st.idx + 8,  &hi0, 8);
        std::memcpy(st.idx + 12, &hi1, 8);
        return st;
#endif
    }

    // Invert STM perspective: idx(O, P) = max_idx - idx(P, O) (used for parent inversion and PASS)
    __attribute__((always_inline)) static inline MoState3 invert_v3(MoState3 st) noexcept {
        const auto& mp = tables_v3().max_idx_pad;
#if defined(__ARM_NEON) || defined(__aarch64__)
        return MoState3{
            vsubq_u16(vld1q_u16(mp.data() + 0), st.lo),
            vsubq_u16(vld1q_u16(mp.data() + 8), st.hi)
        };
#else
        MoState3 out{};
        for (int p = 0; p < kV3NumPatterns; ++p) {
            out.idx[p] = static_cast<uint16_t>(mp[static_cast<size_t>(p)] - st.idx[p]);
        }
        return out;
#endif
    }

    // Advance inverted parent state inv_st = idx(O, P) by move (sq, flipped) -> child STM state idx(cP, cO)
    [[gnu::noinline]]
    static MoState3 step_from_inv_v3(MoState3 inv_st, int sq, uint64_t flipped) noexcept {
        const auto& tbl = tables_v3();
#if defined(__ARM_NEON) || defined(__aarch64__)
        auto ctz_or_64 = [](uint64_t x) noexcept -> uint64_t {
#if defined(__aarch64__)
            uint64_t r;
            __asm__("rbit %0, %1\n\tclz %0, %0" : "=&r"(r) : "r"(x));
            return r;
#else
            return x ? static_cast<uint64_t>(__builtin_ctzll(x)) : 64ULL;
#endif
        };
        const uintptr_t base = reinterpret_cast<uintptr_t>(tbl.delta_pow3.data());
        const uintptr_t x2_base = reinterpret_cast<uintptr_t>(tbl.delta_pow3_x2.data());
        constexpr uintptr_t kRowBytes = sizeof(tbl.delta_pow3[0]);
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(base + static_cast<uintptr_t>(sq) * kRowBytes);
        const uint64_t f0 = ctz_or_64(flipped);
        const uint64_t f1_mask = flipped & (flipped - 1ULL);
        const uint64_t f1 = ctz_or_64(f1_mask);
        uint64_t f2 = f1_mask & (f1_mask - 1ULL);
        const uint16_t* fp2_0 = reinterpret_cast<const uint16_t*>(x2_base + static_cast<uintptr_t>(f0) * kRowBytes);
        const uint16_t* fp2_1 = reinterpret_cast<const uint16_t*>(x2_base + static_cast<uintptr_t>(f1) * kRowBytes);
        uint16x8_t lo = vaddq_u16(vaddq_u16(inv_st.lo, vld1q_u16(sp + 0)),
                                  vaddq_u16(vld1q_u16(fp2_0 + 0), vld1q_u16(fp2_1 + 0)));
        uint16x8_t hi = vaddq_u16(vaddq_u16(inv_st.hi, vld1q_u16(sp + 8)),
                                  vaddq_u16(vld1q_u16(fp2_0 + 8), vld1q_u16(fp2_1 + 8)));
        if (__builtin_expect(f2 != 0ULL, 0)) {
            do {
                const int fsq = bb::ctz(f2);
                f2 &= (f2 - 1ULL);
                const uint16_t* fp2 = reinterpret_cast<const uint16_t*>(x2_base + static_cast<uintptr_t>(fsq) * kRowBytes);
                lo = vaddq_u16(lo, vld1q_u16(fp2 + 0));
                hi = vaddq_u16(hi, vld1q_u16(fp2 + 8));
            } while (f2);
        }
        return MoState3{lo, hi};
#else
        MoState3 out{};
        const auto& sd = tbl.delta_pow3[static_cast<size_t>(sq)];
        for (int p = 0; p < kV3NumPatterns; ++p) {
            out.idx[p] = static_cast<uint16_t>(inv_st.idx[p] + sd[static_cast<size_t>(p)]);
        }
        uint64_t f = flipped;
        while (f) {
            const int fsq = bb::ctz(f);
            f &= (f - 1);
            const auto& fd = tbl.delta_pow3[static_cast<size_t>(fsq)];
            for (int p = 0; p < kV3NumPatterns; ++p) {
                out.idx[p] = static_cast<uint16_t>(out.idx[p] + 2u * fd[static_cast<size_t>(p)]);
            }
        }
        return out;
#endif
    }

    const int8_t* stage_weights_v3(int empties) const noexcept {
        const int par   = empties & 1;
        const int stage = (num_stages_v3 == 2) ? par : 0;
        return weights_v3.data() + static_cast<size_t>(stage) * static_cast<size_t>(kV3NumStates);
    }

    int32_t stage_bias_v3(int empties) const noexcept {
        return bias_v3[empties & 1];
    }

    [[gnu::noinline]]
    static int32_t evaluate_state_v3_with_ptr(MoState3 st, const int8_t* w, int32_t b) noexcept {
        static_assert(kV3NumPatterns == 14, "Unrolled accumulator expects 14 patterns");
#if defined(__ARM_NEON) || defined(__aarch64__)
        const uint64_t u00 = vgetq_lane_u64(vreinterpretq_u64_u16(st.lo), 0);
        const uint64_t u01 = vgetq_lane_u64(vreinterpretq_u64_u16(st.lo), 1);
        const uint64_t u10 = vgetq_lane_u64(vreinterpretq_u64_u16(st.hi), 0);
        const uint64_t u11 = vgetq_lane_u64(vreinterpretq_u64_u16(st.hi), 1);
        const int8_t* w1 = w + kV3PatOff[4];
        const int8_t* w2 = w + kV3PatOff[8];
        const int8_t* w3 = w + kV3PatOff[10];
        const int32_t s0 = static_cast<int32_t>(w[static_cast<uint16_t>(u00)])
                         + static_cast<int32_t>(w[static_cast<uint16_t>(u00 >> 16)])
                         + static_cast<int32_t>(w1[static_cast<uint16_t>(u01)])
                         + static_cast<int32_t>(w1[static_cast<uint16_t>(u01 >> 16)]);
        const int32_t s1 = static_cast<int32_t>(w[static_cast<uint16_t>(u00 >> 32)])
                         + static_cast<int32_t>(w[static_cast<uint16_t>(u00 >> 48)])
                         + static_cast<int32_t>(w1[static_cast<uint16_t>(u01 >> 32)])
                         + static_cast<int32_t>(w1[static_cast<uint16_t>(u01 >> 48)]);
        const int32_t s2 = static_cast<int32_t>(w2[static_cast<uint16_t>(u10)])
                         + static_cast<int32_t>(w2[static_cast<uint16_t>(u10 >> 16)])
                         + static_cast<int32_t>(w3[static_cast<uint16_t>(u11)]);
        const int32_t s3 = static_cast<int32_t>(w3[static_cast<uint16_t>(u10 >> 32)])
                         + static_cast<int32_t>(w3[static_cast<uint16_t>(u10 >> 48)])
                         + static_cast<int32_t>(w3[static_cast<uint16_t>(u11 >> 16)]);
        return std::clamp<int32_t>((b + (s0 + s1) + (s2 + s3)) * 16, -SCORE_MAX, SCORE_MAX);
#else
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        const int8_t* w0 = w + kV3PatOff[0];
        const int8_t* w1 = w + kV3PatOff[4];
        const int8_t* w2 = w + kV3PatOff[8];
        const int8_t* w3 = w + kV3PatOff[10];
        const uint16_t* idx = st.idx;
        s0 += static_cast<int32_t>(w0[idx[0]]);
        s1 += static_cast<int32_t>(w0[idx[1]]);
        s2 += static_cast<int32_t>(w0[idx[2]]);
        s3 += static_cast<int32_t>(w0[idx[3]]);
        s0 += static_cast<int32_t>(w1[idx[4]]);
        s1 += static_cast<int32_t>(w1[idx[5]]);
        s2 += static_cast<int32_t>(w1[idx[6]]);
        s3 += static_cast<int32_t>(w1[idx[7]]);
        s0 += static_cast<int32_t>(w2[idx[8]]);
        s1 += static_cast<int32_t>(w2[idx[9]]);
        s2 += static_cast<int32_t>(w3[idx[10]]);
        s3 += static_cast<int32_t>(w3[idx[11]]);
        s0 += static_cast<int32_t>(w3[idx[12]]);
        s1 += static_cast<int32_t>(w3[idx[13]]);
        return std::clamp<int32_t>((b + s0 + s1 + s2 + s3) * 16, -SCORE_MAX, SCORE_MAX);
#endif
    }

    // Fused step_from_inv_v3 + evaluate_state_v3_with_ptr (eliminates double noinline call + 128b->64b STL stall)
    [[gnu::noinline]]
    static int32_t step_and_eval_v3(const MoState3& inv_st, int sq, uint64_t flipped,
                                    const int8_t* w, int32_t b,
                                    MoState3* out_child = nullptr) noexcept {
        static_assert(kV3NumPatterns == 14, "Unrolled accumulator expects 14 patterns");
        const auto& tbl = tables_v3();
#if defined(__ARM_NEON) || defined(__aarch64__)
        auto ctz_or_64 = [](uint64_t x) noexcept -> uint64_t {
#if defined(__aarch64__)
            uint64_t r;
            __asm__("rbit %0, %1\n\tclz %0, %0" : "=&r"(r) : "r"(x));
            return r;
#else
            return x ? static_cast<uint64_t>(__builtin_ctzll(x)) : 64ULL;
#endif
        };
        const uintptr_t base = reinterpret_cast<uintptr_t>(tbl.delta_pow3.data());
        const uintptr_t x2_base = reinterpret_cast<uintptr_t>(tbl.delta_pow3_x2.data());
        constexpr uintptr_t kRowBytes = sizeof(tbl.delta_pow3[0]);
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(base + static_cast<uintptr_t>(sq) * kRowBytes);
        const uint64_t f0 = ctz_or_64(flipped);
        const uint64_t f1_mask = flipped & (flipped - 1ULL);
        const uint64_t f1 = ctz_or_64(f1_mask);
        uint64_t f2 = f1_mask & (f1_mask - 1ULL);
        const uint16_t* fp2_0 = reinterpret_cast<const uint16_t*>(x2_base + static_cast<uintptr_t>(f0) * kRowBytes);
        const uint16_t* fp2_1 = reinterpret_cast<const uint16_t*>(x2_base + static_cast<uintptr_t>(f1) * kRowBytes);
        uint16x8_t lo = vaddq_u16(vaddq_u16(inv_st.lo, vld1q_u16(sp + 0)),
                                  vaddq_u16(vld1q_u16(fp2_0 + 0), vld1q_u16(fp2_1 + 0)));
        uint16x8_t hi = vaddq_u16(vaddq_u16(inv_st.hi, vld1q_u16(sp + 8)),
                                  vaddq_u16(vld1q_u16(fp2_0 + 8), vld1q_u16(fp2_1 + 8)));
        if (__builtin_expect(f2 != 0ULL, 0)) {
            do {
                const int fsq = bb::ctz(f2);
                f2 &= (f2 - 1ULL);
                const uint16_t* fp2 = reinterpret_cast<const uint16_t*>(x2_base + static_cast<uintptr_t>(fsq) * kRowBytes);
                lo = vaddq_u16(lo, vld1q_u16(fp2 + 0));
                hi = vaddq_u16(hi, vld1q_u16(fp2 + 8));
            } while (f2);
        }
        if (out_child != nullptr) {
            out_child->lo = lo;
            out_child->hi = hi;
        }
        const uint64_t u00 = vgetq_lane_u64(vreinterpretq_u64_u16(lo), 0);
        const uint64_t u01 = vgetq_lane_u64(vreinterpretq_u64_u16(lo), 1);
        const uint64_t u10 = vgetq_lane_u64(vreinterpretq_u64_u16(hi), 0);
        const uint64_t u11 = vgetq_lane_u64(vreinterpretq_u64_u16(hi), 1);
        const int8_t* w1 = w + kV3PatOff[4];
        const int8_t* w2 = w + kV3PatOff[8];
        const int8_t* w3 = w + kV3PatOff[10];
        const int32_t s0 = static_cast<int32_t>(w[static_cast<uint16_t>(u00)])
                         + static_cast<int32_t>(w[static_cast<uint16_t>(u00 >> 16)])
                         + static_cast<int32_t>(w1[static_cast<uint16_t>(u01)])
                         + static_cast<int32_t>(w1[static_cast<uint16_t>(u01 >> 16)]);
        const int32_t s1 = static_cast<int32_t>(w[static_cast<uint16_t>(u00 >> 32)])
                         + static_cast<int32_t>(w[static_cast<uint16_t>(u00 >> 48)])
                         + static_cast<int32_t>(w1[static_cast<uint16_t>(u01 >> 32)])
                         + static_cast<int32_t>(w1[static_cast<uint16_t>(u01 >> 48)]);
        const int32_t s2 = static_cast<int32_t>(w2[static_cast<uint16_t>(u10)])
                         + static_cast<int32_t>(w2[static_cast<uint16_t>(u10 >> 16)])
                         + static_cast<int32_t>(w3[static_cast<uint16_t>(u11)]);
        const int32_t s3 = static_cast<int32_t>(w3[static_cast<uint16_t>(u10 >> 32)])
                         + static_cast<int32_t>(w3[static_cast<uint16_t>(u10 >> 48)])
                         + static_cast<int32_t>(w3[static_cast<uint16_t>(u11 >> 16)]);
        return std::clamp<int32_t>((b + (s0 + s1) + (s2 + s3)) * 16, -SCORE_MAX, SCORE_MAX);
#else
        const MoState3 c = step_from_inv_v3(inv_st, sq, flipped);
        if (out_child != nullptr) *out_child = c;
        return evaluate_state_v3_with_ptr(c, w, b);
#endif
    }

    int32_t evaluate_state_v3(MoState3 st, int empties) const noexcept {
        if (!is_v3()) {
            return 0;
        }
        return evaluate_state_v3_with_ptr(st, stage_weights_v3(empties), stage_bias_v3(empties));
    }

    // Fast L2-resident STM score in SCORE_UNIT (128 = 1 disc)
    int32_t evaluate(uint64_t P, uint64_t O, int empties) const noexcept {
        if (is_v3()) {
            return evaluate_state_v3(init_state_v3(P, O), empties);
        }
        if (is_v2()) {
            [[maybe_unused]] const auto& tbl = tables_v2();
            const int stage = v2_stage(empties);
            const int8_t* w = weights_v2.data() + static_cast<size_t>(stage) * static_cast<size_t>(kV2NumStates);

            alignas(16) uint16_t idx[kV2PaddedLanes];
            compute_indices_v2(P, O, idx);
            const uint32_t* po = tbl.pat_offset.data();

            int32_t s0 = bias_v2[stage], s1 = 0, s2 = 0, s3 = 0;
            for (int p = 0; p < 20; p += 4) {
                s0 += static_cast<int32_t>(w[po[p + 0] + idx[p + 0]]);
                s1 += static_cast<int32_t>(w[po[p + 1] + idx[p + 1]]);
                s2 += static_cast<int32_t>(w[po[p + 2] + idx[p + 2]]);
                s3 += static_cast<int32_t>(w[po[p + 3] + idx[p + 3]]);
            }
            s0 += static_cast<int32_t>(w[po[20] + idx[20]]);
            s1 += static_cast<int32_t>(w[po[21] + idx[21]]);
            return v2_to_score_unit(s0 + s1 + s2 + s3);
        }

        const int par = empties & 1;
        const int16_t* tbl_p = weights[par];

        uint32_t off[kNumPatterns];
        compute_offsets(P, O, off);

        for (int p = 0; p < kNumPatterns; ++p) {
            __builtin_prefetch(tbl_p + off[p], 0, 3);
        }

        int32_t sum = bias[par];
        for (int p = 0; p < kNumPatterns; ++p) {
            sum += static_cast<int32_t>(tbl_p[off[p]]);
        }
        return std::clamp<int32_t>(asr32<2>(sum), -SCORE_MAX, SCORE_MAX);
    }

    // Pure scalar reference for CI bit-exact verification
    int32_t evaluate_scalar_ref(uint64_t P, uint64_t O, int empties) const noexcept {
        uint8_t trit[64];
        for (int sq = 0; sq < 64; ++sq) {
            const uint64_t bit = 1ULL << sq;
            trit[sq] = (O & bit) ? 2u : ((P & bit) ? 0u : 1u);
        }
        if (is_v3()) {
            const auto& tbl = tables_v3();
            const int par = empties & 1;
            const int stage = (num_stages_v3 == 2) ? par : 0;
            const int8_t* w = weights_v3.data() + static_cast<size_t>(stage) * static_cast<size_t>(kV3NumStates);
            int32_t sum = bias_v3[par];
            for (int p = 0; p < kV3NumPatterns; ++p) {
                const auto& ps = tbl.pats[static_cast<size_t>(p)];
                uint32_t idx = 0;
                uint32_t mul = 1;
                for (int i = 0; i < ps.num_cells; ++i) {
                    idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                    mul *= 3u;
                }
                sum += static_cast<int32_t>(w[ps.table_offset + idx]);
            }
            return std::clamp<int32_t>(sum * 16, -SCORE_MAX, SCORE_MAX);
        }
        if (is_v2()) {
            [[maybe_unused]] const auto& tbl = tables_v2();
            const int stage = v2_stage(empties);
            const int8_t* w = weights_v2.data() + static_cast<size_t>(stage) * static_cast<size_t>(kV2NumStates);
            int32_t sum = bias_v2[stage];
            for (int p = 0; p < kV2NumPatterns; ++p) {
                const auto& ps = tbl.pats[static_cast<size_t>(p)];
                uint32_t idx = 0;
                uint32_t mul = 1;
                for (int i = 0; i < ps.num_cells; ++i) {
                    idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                    mul *= 3u;
                }
                sum += static_cast<int32_t>(w[ps.table_offset + idx]);
            }
            return v2_to_score_unit(sum);
        }
        const auto& tbl = tables();
        const int par = empties & 1;
        int32_t sum = bias[par];
        for (int p = 0; p < kNumPatterns; ++p) {
            const auto& ps = tbl.pats[static_cast<size_t>(p)];
            uint32_t idx = 0;
            uint32_t mul = 1;
            for (int i = 0; i < ps.num_cells; ++i) {
                idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                mul *= 3u;
            }
            sum += static_cast<int32_t>(weights[par][ps.table_offset + idx]);
        }
        return std::clamp<int32_t>(asr32<2>(sum), -SCORE_MAX, SCORE_MAX);
    }

    void symmetrize() noexcept {
        if (is_v3()) {
            const auto& cmap = tables_v3().canon_map;
            for (int st = 0; st < num_stages_v3; ++st) {
                int8_t* w = weights_v3.data() + static_cast<size_t>(st) * static_cast<size_t>(kV3NumStates);
                for (int s = 0; s < kV3NumStates; ++s) {
                    const uint32_t c = cmap[static_cast<size_t>(s)];
                    if (c != static_cast<uint32_t>(s)) {
                        w[s] = w[c];
                    }
                }
            }
            return;
        }
        if (is_v2()) {
            const auto& cmap = tables_v2().canon_map;
            for (int st = 0; st < kV2NumStages; ++st) {
                int8_t* w = weights_v2.data() + static_cast<size_t>(st) * static_cast<size_t>(kV2NumStates);
                for (int s = 0; s < kV2NumStates; ++s) {
                    const uint32_t c = cmap[static_cast<size_t>(s)];
                    if (c != static_cast<uint32_t>(s)) {
                        w[s] = w[c];
                    }
                }
            }
            return;
        }
        const auto& cmap = tables().canon_map;
        for (int par = 0; par < kNumParities; ++par) {
            for (int s = 0; s < kNumStates; ++s) {
                const uint32_t c = cmap[static_cast<size_t>(s)];
                if (c != static_cast<uint32_t>(s)) {
                    weights[par][s] = weights[par][c];
                }
            }
        }
    }

    bool save(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) return false;

        if (is_v3()) {
            const uint64_t w_bytes = static_cast<uint64_t>(weights_v3.byte_size());
            const uint64_t b_bytes = sizeof(bias_v3);
            uint64_t ck = fnv1a64(weights_v3.data(), static_cast<size_t>(w_bytes));
            const auto* bp = reinterpret_cast<const uint8_t*>(bias_v3);
            for (size_t i = 0; i < b_bytes; ++i) {
                ck ^= static_cast<uint64_t>(bp[i]);
                ck *= 0x100000001B3ULL;
            }

            EgMoHeader hdr{};
            std::memcpy(hdr.magic, "EGMO3\0\0\0", 8);
            hdr.version          = 3u;
            hdr.num_states       = static_cast<uint32_t>(kV3NumStates);
            hdr.payload_bytes    = w_bytes + b_bytes;
            hdr.checksum_fnv1a64 = ck;

            ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            ofs.write(reinterpret_cast<const char*>(weights_v3.data()), static_cast<std::streamsize>(w_bytes));
            ofs.write(reinterpret_cast<const char*>(bias_v3), static_cast<std::streamsize>(b_bytes));
            ofs.flush();
            return static_cast<bool>(ofs);
        }

        if (is_v2()) {
            const uint64_t w_bytes = static_cast<uint64_t>(weights_v2.byte_size());
            const uint64_t b_bytes = sizeof(bias_v2);
            uint64_t ck = fnv1a64(weights_v2.data(), static_cast<size_t>(w_bytes));
            const auto* bp = reinterpret_cast<const uint8_t*>(bias_v2);
            for (size_t i = 0; i < b_bytes; ++i) {
                ck ^= static_cast<uint64_t>(bp[i]);
                ck *= 0x100000001B3ULL;
            }

            EgMoHeader hdr{};
            std::memcpy(hdr.magic, "EGMO2\0\0\0", 8);
            hdr.version          = 2u;
            hdr.num_states       = static_cast<uint32_t>(kV2NumStates);
            hdr.payload_bytes    = w_bytes + b_bytes;
            hdr.checksum_fnv1a64 = ck;

            ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            ofs.write(reinterpret_cast<const char*>(weights_v2.data()), static_cast<std::streamsize>(w_bytes));
            ofs.write(reinterpret_cast<const char*>(bias_v2), static_cast<std::streamsize>(b_bytes));
            ofs.flush();
            return static_cast<bool>(ofs);
        }

        const uint64_t w_bytes = sizeof(weights);
        const uint64_t b_bytes = sizeof(bias);
        uint64_t ck = fnv1a64(weights, static_cast<size_t>(w_bytes));
        const auto* bp = reinterpret_cast<const uint8_t*>(bias);
        for (size_t i = 0; i < b_bytes; ++i) {
            ck ^= static_cast<uint64_t>(bp[i]);
            ck *= 0x100000001B3ULL;
        }

        EgMoHeader hdr{};
        std::memcpy(hdr.magic, "P2CEGMO\0", 8);
        hdr.version          = 1u;
        hdr.num_states       = static_cast<uint32_t>(kNumStates);
        hdr.payload_bytes    = w_bytes + b_bytes;
        hdr.checksum_fnv1a64 = ck;

        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(weights), static_cast<std::streamsize>(w_bytes));
        ofs.write(reinterpret_cast<const char*>(bias), static_cast<std::streamsize>(b_bytes));
        ofs.flush();
        return static_cast<bool>(ofs);
    }

    bool load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;

        EgMoHeader hdr{};
        if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;

        if (std::memcmp(hdr.magic, "EGMO3\0\0\0", 8) == 0 && hdr.version == 3u) {
            constexpr uint64_t b_bytes = sizeof(bias_v3);
            constexpr uint64_t w1_bytes = static_cast<uint64_t>(kV3NumStates);
            constexpr uint64_t w2_bytes = 2ULL * static_cast<uint64_t>(kV3NumStates);
            if (hdr.num_states != static_cast<uint32_t>(kV3NumStates)) return false;

            int detected_stages = 0;
            uint64_t w_bytes = 0;
            if (hdr.payload_bytes == w1_bytes + b_bytes) {
                detected_stages = 1;
                w_bytes = w1_bytes;
            } else if (hdr.payload_bytes == w2_bytes + b_bytes) {
                detected_stages = 2;
                w_bytes = w2_bytes;
            } else {
                return false;
            }

            auto tmp = std::make_unique<EndgameMoEval>();
            tmp->init_v3(detected_stages);
            if (!ifs.read(reinterpret_cast<char*>(tmp->weights_v3.data()), static_cast<std::streamsize>(w_bytes))) {
                return false;
            }
            if (!ifs.read(reinterpret_cast<char*>(tmp->bias_v3), static_cast<std::streamsize>(b_bytes))) {
                return false;
            }
            uint64_t ck = fnv1a64(tmp->weights_v3.data(), static_cast<size_t>(w_bytes));
            const auto* bp = reinterpret_cast<const uint8_t*>(tmp->bias_v3);
            for (size_t i = 0; i < b_bytes; ++i) {
                ck ^= static_cast<uint64_t>(bp[i]);
                ck *= 0x100000001B3ULL;
            }
            if (ck != hdr.checksum_fnv1a64) return false;

            tmp->loaded = true;
            *this = std::move(*tmp);
            return true;
        }

        if (std::memcmp(hdr.magic, "EGMO2\0\0\0", 8) == 0 && hdr.version == 2u) {
            constexpr uint64_t w_bytes = static_cast<uint64_t>(kV2NumStages) * static_cast<uint64_t>(kV2NumStates);
            constexpr uint64_t b_bytes = sizeof(bias_v2);
            if (hdr.num_states != static_cast<uint32_t>(kV2NumStates)) return false;
            if (hdr.payload_bytes != w_bytes + b_bytes) return false;

            auto tmp = std::make_unique<EndgameMoEval>();
            tmp->init_v2();
            if (!ifs.read(reinterpret_cast<char*>(tmp->weights_v2.data()), static_cast<std::streamsize>(w_bytes))) {
                return false;
            }
            if (!ifs.read(reinterpret_cast<char*>(tmp->bias_v2), static_cast<std::streamsize>(b_bytes))) {
                return false;
            }
            uint64_t ck = fnv1a64(tmp->weights_v2.data(), static_cast<size_t>(w_bytes));
            const auto* bp = reinterpret_cast<const uint8_t*>(tmp->bias_v2);
            for (size_t i = 0; i < b_bytes; ++i) {
                ck ^= static_cast<uint64_t>(bp[i]);
                ck *= 0x100000001B3ULL;
            }
            if (ck != hdr.checksum_fnv1a64) return false;

            tmp->loaded = true;
            *this = std::move(*tmp);
            return true;
        }

        const uint64_t w_bytes = sizeof(weights);
        const uint64_t b_bytes = sizeof(bias);
        if (std::memcmp(hdr.magic, "P2CEGMO\0", 8) != 0) return false;
        if (hdr.version != 1u) return false;
        if (hdr.num_states != static_cast<uint32_t>(kNumStates)) return false;
        if (hdr.payload_bytes != w_bytes + b_bytes) return false;

        auto tmp = std::make_unique<EndgameMoEval>();
        if (!ifs.read(reinterpret_cast<char*>(tmp->weights), static_cast<std::streamsize>(w_bytes))) {
            return false;
        }
        if (!ifs.read(reinterpret_cast<char*>(tmp->bias), static_cast<std::streamsize>(b_bytes))) {
            return false;
        }

        uint64_t ck = fnv1a64(tmp->weights, static_cast<size_t>(w_bytes));
        const auto* bp = reinterpret_cast<const uint8_t*>(tmp->bias);
        for (size_t i = 0; i < b_bytes; ++i) {
            ck ^= static_cast<uint64_t>(bp[i]);
            ck *= 0x100000001B3ULL;
        }
        if (ck != hdr.checksum_fnv1a64) return false;

        tmp->version = 1;
        tmp->loaded  = true;
        *this = std::move(*tmp);
        return true;
    }

    // Zero-config fallback extractor from FusedNTupleEval::Weights (v1).
    template <typename NTupleWeights>
    static std::shared_ptr<EndgameMoEval> extract_from_ntuple(const NTupleWeights& w) {
        auto out = std::make_shared<EndgameMoEval>();
        constexpr int kFusedStates = 111537; // Key-14 (91854) + Center-10 (19683)

        for (int par = 0; par < kNumParities; ++par) {
            double bias_sum = 0.0;
            int cnt = 0;
            for (int ply = 36; ply <= 52; ++ply) {
                if ((ply & 1) != par) continue;
                bias_sum += static_cast<double>(w.head.linear_bias[ply]);
                ++cnt;
            }
            out->bias[par] = (cnt > 0)
                ? static_cast<int32_t>(std::lround(bias_sum / (4.0 * static_cast<double>(cnt))))
                : 0;
        }

        for (int par = 0; par < kNumParities; ++par) {
            int plies[12]{};
            int n_p = 0;
            for (int ply = 36; ply <= 52; ++ply) {
                if ((ply & 1) == par) plies[n_p++] = ply;
            }
            const double inv = (n_p > 0) ? (1.0 / (4.0 * static_cast<double>(n_p))) : 0.0;
            for (int s = 0; s < kNumStates; ++s) {
                double sum = 0.0;
                for (int pi = 0; pi < n_p; ++pi) {
                    const int ply = plies[pi];
                    const int blk = (ply / 8) * 2 + (ply & 1);
                    const int sub = (ply / 2) & 3;
                    sum += static_cast<double>(w.fused[static_cast<size_t>(blk) * kFusedStates + s].w[sub]);
                }
                const long q = std::lround(sum * inv);
                out->weights[par][s] = static_cast<int16_t>(std::clamp<long>(q, -32767L, 32767L));
            }
        }
        out->symmetrize();
        out->loaded = true;
        return out;
    }

private:
    static void compute_d1_eff_scalar(const D1State& st, int sq, uint64_t flipped,
                                      uint16_t eff_buf[kV2PaddedLanes]) noexcept {
        [[maybe_unused]] const auto& tbl = tables_v2();
        std::memcpy(eff_buf, st.base, sizeof(uint16_t) * kV2PaddedLanes);
        for (int p = 0; p < kV2NumPatterns; ++p) {
            eff_buf[p] = static_cast<uint16_t>(eff_buf[p] + tbl.delta_pow3[static_cast<size_t>(sq)][static_cast<size_t>(p)]);
        }
        uint64_t f = flipped;
        while (f) {
            const int fsq = bb::ctz(f);
            f &= (f - 1);
            const auto& fd = tbl.delta_pow3[static_cast<size_t>(fsq)];
            for (int p = 0; p < kV2NumPatterns; ++p) {
                eff_buf[p] = static_cast<uint16_t>(eff_buf[p] + 2u * fd[static_cast<size_t>(p)]);
            }
        }
    }

    static MoTables build_tables() {
        struct BaseDef {
            uint8_t num_cells;
            uint8_t cells[10];
        };
        auto c = [](int r, int col) constexpr -> uint8_t {
            return static_cast<uint8_t>(r * 8 + col);
        };
        const std::array<BaseDef, kNumTypes> bases = {{
            {10, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,1),c(1,6)}},
            { 9, {c(0,0),c(0,1),c(0,2),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(2,2),0}},
            { 8, {c(0,0),c(1,1),c(2,2),c(3,3),c(4,4),c(5,5),c(6,6),c(7,7),0,0}},
            { 8, {c(1,0),c(1,1),c(1,2),c(1,3),c(1,4),c(1,5),c(1,6),c(1,7),0,0}}
        }};

        uint32_t pow3_arr[11];
        pow3_arr[0] = 1u;
        for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;

        MoTables tbl{};
        int pat_idx = 0;
        uint32_t off = 0;

        for (int tid = 0; tid < kNumTypes; ++tid) {
            const auto& bd    = bases[tid];
            const int k       = bd.num_cells;
            const uint32_t sc = pow3_arr[k];

            uint64_t base_mask = 0ULL;
            for (int i = 0; i < k; ++i) base_mask |= (1ULL << bd.cells[i]);

            uint8_t num_stab = 0;
            uint8_t stab_perms[8][10]{};
            std::vector<uint64_t> seen_masks;

            for (int sym = 0; sym < 8; ++sym) {
                uint64_t m = 0ULL;
                uint8_t transformed[10]{};
                for (int i = 0; i < k; ++i) {
                    transformed[i] = static_cast<uint8_t>(d4_sq(bd.cells[i], sym));
                    m |= (1ULL << transformed[i]);
                }
                if (m == base_mask) {
                    const uint8_t si = num_stab++;
                    for (int i = 0; i < k; ++i) {
                        for (int j = 0; j < k; ++j) {
                            if (transformed[i] == bd.cells[j]) {
                                stab_perms[si][i] = static_cast<uint8_t>(j);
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
                    auto& ps        = tbl.pats[pat_idx++];
                    ps.type_id      = static_cast<uint8_t>(tid);
                    ps.num_cells    = bd.num_cells;
                    ps.state_count  = sc;
                    ps.max_idx      = sc - 1u;
                    ps.table_offset = off;
                    for (int i = 0; i < k; ++i) ps.cells[i] = transformed[i];
                }
            }

            uint8_t digits[10]{};
            for (uint32_t s = 0; s < sc; ++s) {
                uint32_t tmp = s;
                for (int i = 0; i < k; ++i) {
                    digits[i] = static_cast<uint8_t>(tmp % 3u);
                    tmp /= 3u;
                }
                uint32_t canon = s;
                for (uint8_t si = 1; si < num_stab; ++si) {
                    uint32_t ps = 0;
                    for (int i = 0; i < k; ++i) {
                        ps += static_cast<uint32_t>(digits[stab_perms[si][i]]) * pow3_arr[i];
                    }
                    if (ps < canon) canon = ps;
                }
                tbl.canon_map[off + s] = off + canon;
            }
            off += sc;
        }
        return tbl;
    }

    static V2Tables build_tables_v2() {
        struct BaseDef {
            uint8_t num_cells;
            uint8_t cells[10];
        };
        auto c = [](int r, int col) constexpr -> uint8_t {
            return static_cast<uint8_t>(r * 8 + col);
        };
        const std::array<BaseDef, kV2NumTypes> bases = {{
            {10, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,1),c(1,6)}}, // Edge+2X   (4 x 59,049)
            { 9, {c(0,0),c(0,1),c(0,2),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(2,2),0}},      // Corner3x3 (4 x 19,683)
            { 8, {c(0,0),c(1,1),c(2,2),c(3,3),c(4,4),c(5,5),c(6,6),c(7,7),0,0}},           // Diag8     (2 x 6,561)
            { 8, {c(1,0),c(1,1),c(1,2),c(1,3),c(1,4),c(1,5),c(1,6),c(1,7),0,0}},           // Line2     (4 x 6,561)
            { 8, {c(2,0),c(2,1),c(2,2),c(2,3),c(2,4),c(2,5),c(2,6),c(2,7),0,0}},           // Line3     (4 x 6,561)
            { 8, {c(3,0),c(3,1),c(3,2),c(3,3),c(3,4),c(3,5),c(3,6),c(3,7),0,0}}            // Line4     (4 x 6,561)
        }};

        uint32_t pow3_arr[11];
        pow3_arr[0] = 1u;
        for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;

        V2Tables tbl{};
        int pat_idx = 0;
        uint32_t off = 0;

        for (int tid = 0; tid < kV2NumTypes; ++tid) {
            const auto& bd    = bases[static_cast<size_t>(tid)];
            const int k       = bd.num_cells;
            const uint32_t sc = pow3_arr[k];

            uint64_t base_mask = 0ULL;
            for (int i = 0; i < k; ++i) base_mask |= (1ULL << bd.cells[i]);

            uint8_t num_stab = 0;
            uint8_t stab_perms[8][10]{};
            std::vector<uint64_t> seen_masks;

            for (int sym = 0; sym < 8; ++sym) {
                uint64_t m = 0ULL;
                uint8_t transformed[10]{};
                for (int i = 0; i < k; ++i) {
                    transformed[i] = static_cast<uint8_t>(d4_sq(bd.cells[i], sym));
                    m |= (1ULL << transformed[i]);
                }
                if (m == base_mask) {
                    const uint8_t si = num_stab++;
                    for (int i = 0; i < k; ++i) {
                        for (int j = 0; j < k; ++j) {
                            if (transformed[i] == bd.cells[j]) {
                                stab_perms[si][i] = static_cast<uint8_t>(j);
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
                    auto& ps        = tbl.pats[static_cast<size_t>(pat_idx)];
                    ps.type_id      = static_cast<uint8_t>(tid);
                    ps.num_cells    = bd.num_cells;
                    ps.state_count  = sc;
                    ps.max_idx      = sc - 1u;
                    ps.table_offset = off;
                    tbl.max_idx_pad[static_cast<size_t>(pat_idx)] = static_cast<uint16_t>(sc - 1u);
                    tbl.pat_offset[static_cast<size_t>(pat_idx)]  = off;
                    for (int i = 0; i < k; ++i) {
                        ps.cells[i] = transformed[i];
                        tbl.delta_pow3[transformed[i]][static_cast<size_t>(pat_idx)] =
                            static_cast<uint16_t>(pow3_arr[i]);
                    }
                    ++pat_idx;
                }
            }

            uint8_t digits[10]{};
            for (uint32_t s = 0; s < sc; ++s) {
                uint32_t tmp = s;
                for (int i = 0; i < k; ++i) {
                    digits[i] = static_cast<uint8_t>(tmp % 3u);
                    tmp /= 3u;
                }
                uint32_t canon = s;
                for (uint8_t si = 1; si < num_stab; ++si) {
                    uint32_t ps = 0;
                    for (int i = 0; i < k; ++i) {
                        ps += static_cast<uint32_t>(digits[stab_perms[si][i]]) * pow3_arr[i];
                    }
                    if (ps < canon) canon = ps;
                }
                tbl.canon_map[off + s] = off + canon;
            }
            off += sc;
        }
        return tbl;
    }

    static V3Tables build_tables_v3() {
        struct BaseDef {
            uint8_t num_cells;
            uint8_t cells[10];
        };
        auto c = [](int r, int col) constexpr -> uint8_t {
            return static_cast<uint8_t>(r * 8 + col);
        };
        const std::array<BaseDef, kV3NumTypes> bases = {{
            {10, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,1),c(1,6)}}, // Edge+2X   (4 x 59,049)
            { 9, {c(0,0),c(0,1),c(0,2),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(2,2),0}},      // Corner3x3 (4 x 19,683)
            { 8, {c(0,0),c(1,1),c(2,2),c(3,3),c(4,4),c(5,5),c(6,6),c(7,7),0,0}},           // Diag8     (2 x 6,561)
            { 8, {c(1,0),c(1,1),c(1,2),c(1,3),c(1,4),c(1,5),c(1,6),c(1,7),0,0}}            // Line2     (4 x 6,561)
        }};

        uint32_t pow3_arr[11];
        pow3_arr[0] = 1u;
        for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;

        V3Tables tbl{};
        int pat_idx = 0;
        uint32_t off = 0;

        for (int tid = 0; tid < kV3NumTypes; ++tid) {
            const auto& bd    = bases[static_cast<size_t>(tid)];
            const int k       = bd.num_cells;
            const uint32_t sc = pow3_arr[k];

            uint64_t base_mask = 0ULL;
            for (int i = 0; i < k; ++i) base_mask |= (1ULL << bd.cells[i]);

            uint8_t num_stab = 0;
            uint8_t stab_perms[8][10]{};
            std::vector<uint64_t> seen_masks;

            for (int sym = 0; sym < 8; ++sym) {
                uint64_t m = 0ULL;
                uint8_t transformed[10]{};
                for (int i = 0; i < k; ++i) {
                    transformed[i] = static_cast<uint8_t>(d4_sq(bd.cells[i], sym));
                    m |= (1ULL << transformed[i]);
                }
                if (m == base_mask) {
                    const uint8_t si = num_stab++;
                    for (int i = 0; i < k; ++i) {
                        for (int j = 0; j < k; ++j) {
                            if (transformed[i] == bd.cells[j]) {
                                stab_perms[si][i] = static_cast<uint8_t>(j);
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
                    auto& ps        = tbl.pats[static_cast<size_t>(pat_idx)];
                    ps.type_id      = static_cast<uint8_t>(tid);
                    ps.num_cells    = bd.num_cells;
                    ps.state_count  = sc;
                    ps.max_idx      = sc - 1u;
                    ps.table_offset = off;
                    tbl.max_idx_pad[static_cast<size_t>(pat_idx)] = static_cast<uint16_t>(sc - 1u);
                    tbl.pat_offset[static_cast<size_t>(pat_idx)]  = off;
                    for (int i = 0; i < k; ++i) {
                        ps.cells[i] = transformed[i];
                        tbl.delta_pow3[transformed[i]][static_cast<size_t>(pat_idx)] =
                            static_cast<uint16_t>(pow3_arr[i]);
                    }
                    ++pat_idx;
                }
            }

            uint8_t digits[10]{};
            for (uint32_t s = 0; s < sc; ++s) {
                uint32_t tmp = s;
                for (int i = 0; i < k; ++i) {
                    digits[i] = static_cast<uint8_t>(tmp % 3u);
                    tmp /= 3u;
                }
                uint32_t canon = s;
                for (uint8_t si = 1; si < num_stab; ++si) {
                    uint32_t ps = 0;
                    for (int i = 0; i < k; ++i) {
                        ps += static_cast<uint32_t>(digits[stab_perms[si][i]]) * pow3_arr[i];
                    }
                    if (ps < canon) canon = ps;
                }
                tbl.canon_map[off + s] = off + canon;
            }
            off += sc;
        }
        for (size_t sq = 0; sq < 64; ++sq) {
            for (size_t p = 0; p < kV3PaddedLanes; ++p) {
                tbl.delta_pow3_x2[sq][p] = static_cast<uint16_t>(tbl.delta_pow3[sq][p] << 1);
            }
        }
        return tbl;
    }

    inline static const V3Tables kTablesV3 = build_tables_v3();
};

} // namespace p2c::eval
