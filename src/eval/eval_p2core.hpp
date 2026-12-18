#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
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


inline uint64_t p2core_fnv1a64_update(uint64_t h, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001B3ULL;
    }
    return h;
}

template <int PatternVer = 1>
class P2CoreEvalBase {
public:
    static_assert(PatternVer == 1 || PatternVer == 2 || PatternVer == 3,
                  "P2CoreEvalBase supports PatternVer 1, 2, or 3");
    static constexpr int  kPatternVer         = PatternVer;
    static constexpr bool kHasSurplus         = (PatternVer >= 2);
    static constexpr bool kHasGlobalFeats     = (PatternVer >= 3);
    static constexpr bool kHasQuadBilinear    = (PatternVer >= 3);
    static constexpr int  kSurplusStates      = 65;
    static constexpr int  kParityStates       = 16;
    static constexpr int  kPotMobStates       = 65;
    static constexpr int  kEdgeStabStates     = 33;
    static constexpr int  kQuadBilinearDim    = 8;

    static constexpr bool kIncremental        = true;
    static constexpr bool kHasSigma           = true;
    static constexpr bool kHasFastGate        = false;
    static constexpr bool kHasRegDiff         = true;
    static constexpr bool kHasCascadeFastGate = false;
    static constexpr bool kHasMoDelta         = true;
    static constexpr bool kNeedsLeafMoves     = false;
    static constexpr bool kHasD2ToD1          = true;

    static constexpr int kPrefetchDist        = 0;
    static constexpr int kPrefetchLoc         = 3;

    static constexpr int kNumPlies       = 60;
    static constexpr int kDefaultStages  = 22;
    static constexpr int kMaxStages      = 60;
    static constexpr int kNumStages      = kDefaultStages;
    static constexpr int kNumTypes       = 16;
    static constexpr int kNumGroups      = 8;
    static constexpr int kGroupSize      = 8;
    static constexpr int kNumPatterns    = kNumGroups * kGroupSize; // 64
    static constexpr int kNumNeonRegs    = 8;                       // 64 / 8 = 8 Q-regs
    static constexpr int kMaxSqPats      = (PatternVer == 1) ? 24 : 32;

    // 16 pattern types total state counts:
    //   Group 0 (Edge):        Edge+2X(59049) + Edge+2C(59049)                     = 118,098
    //   Group 1 (CornerCore):  Corner3x3(19683) + Corner3x3+Diag(59049)            =  78,732
    //   Group 2 (CornerWing):  Corner2x5(59049)                                    =  59,049
    //   Group 3 (CornerInner): Corner10_tri(59049) + Inner3x3(19683)               =  78,732
    //   Group 4 (OuterLines):  Line2(6561) + Line3(6561)                           =  13,122
    //   Group 5 (CenterMain):  Line4(6561) + Diag8(6561) + Center2x4(6561)         =  19,683
    //   Group 6 (LongDiags):   Diag7(2187) + Diag6(729)                            =   2,916
    //   Group 7 (ShortDiags):  Diag5(243) + Diag4(81)                              =     324
    static constexpr int kTotalStates    = (PatternVer == 1) ? 370656
                                         : ((PatternVer == 2) ? 468990 : 800442);
    static constexpr std::array<uint32_t, kNumTypes> kTypeOff = (PatternVer == 1)
        ? std::array<uint32_t, kNumTypes>{
              0u, 59049u, 118098u, 137781u, 196830u, 255879u, 314928u, 334611u,
              341172u, 347733u, 354294u, 360855u, 367416u, 369603u, 370332u, 370575u}
        : ((PatternVer == 2)
            ? std::array<uint32_t, kNumTypes>{
                  0u, 59049u, 118098u, 177147u, 236196u, 295245u, 354294u, 373977u,
                  380538u, 387099u, 393660u, 400221u, 406782u, 408969u, 409698u, 409941u}
            : std::array<uint32_t, kNumTypes>{
                  0u, 59049u, 118098u, 177147u, 236196u, 295245u, 354294u, 413343u,
                  472392u, 531441u, 590490u, 649539u, 656100u, 675783u, 682344u, 741393u});

    // v3 mixed int8 / int16 table layout (13 x 10-cell int8 = 767,637 B; 3 x int16 = 32,805 entries)
    static constexpr int kV3NumI8States  = 13 * 59049; // 767,637
    static constexpr int kV3NumI16States = 6561 + 19683 + 6561; // 32,805
    static constexpr std::array<uint32_t, kNumTypes> kV3I8Off = {
        0u, 59049u, 118098u, 177147u, 236196u, 295245u, 354294u, 413343u,
        472392u, 531441u, 590490u, 0u, 0u, 0u, 649539u, 708588u
    };
    static constexpr std::array<uint32_t, kNumTypes> kV3I16Off = {
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        0u, 0u, 0u, 0u, 6561u, 26244u, 0u, 0u
    };
    static constexpr uint8_t kV3FlagStageShifts = 1u; // P2CoreHeader::reserved[0] bit 0
    static constexpr uint8_t kV3FlagFoldedFm    = 2u; // P2CoreHeader::reserved[0] bit 1 (k=16)
    static constexpr uint8_t kV3FlagFoldedFm8   = 4u; // P2CoreHeader::reserved[0] bit 2 (k=8)
    static constexpr int     kFmRank            = 16; // k = 16 (2 NEON int16x8_t regs)
    static constexpr int     kFmNumTypes        = 5;  // T0(Edge8), T3(Corner8), T7(Line2), T10(Diag8), T11(Center2x4)
    static constexpr int     kFmStatesPerType   = 6561; // 3^8
    static constexpr int     kFmTotalPatStates  = kFmNumTypes * kFmStatesPerType; // 32,805
    static constexpr int     kFmNumPatInsts     = 16;   // 4 + 4 + 4 + 2 + 2
    static constexpr float   kFmScaleV          = 64.0f;   // int8_t [-127, 127] -> [-1.984, +1.984]
    static constexpr float   kFmScaleAlpha      = 1024.0f; // int16_t [-4096, 4096] -> [-4.0, +4.0]
    static constexpr std::array<int, kFmNumTypes> kFmSrcType = {0, 3, 7, 10, 11};
    static constexpr bool kEnableD1LprLinear = true; // true: Lin64+FM16 LPR, false: FM16-only LPR

    // V3 64-pattern group bitmasks (disjoint partition of bits 0..63)
    static constexpr uint64_t kV3LinMaskA = 0x0F00000000FFF0FFULL; // 24 inst (w_i8, shift A): 0..7, 12..23, 56..59
    static constexpr uint64_t kV3LinMaskB = 0x000000000F000F00ULL; //  8 inst (w_i8, shift B): 8..11, 24..27
    static constexpr uint64_t kV3LinMaskC = 0xF0003FFFF0000000ULL; // 22 inst (w_i8, shift C): 28..45, 60..63
    static constexpr uint64_t kV3LinMaskD = 0x00FFC00000000000ULL; // 10 inst (w_i16, shift 0): 46..55
    static_assert((kV3LinMaskA ^ kV3LinMaskB ^ kV3LinMaskC ^ kV3LinMaskD) == ~0ULL &&
                  (kV3LinMaskA | kV3LinMaskB | kV3LinMaskC | kV3LinMaskD) == ~0ULL,
                  "V3 linear masks must form a disjoint partition of 0..63");
    static constexpr std::array<uint8_t, kFmNumPatInsts> kFmPatIdx = {
        0, 1, 2, 3, 12, 13, 14, 15, 32, 33, 34, 35, 44, 45, 46, 47
    };
    static constexpr std::array<uint8_t, kFmNumPatInsts> kFmFtOfInst = {
        0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 4, 4
    };

    __attribute__((always_inline)) static inline uint32_t fast_mod_6561(uint16_t x) noexcept {
        // Exact for all x in [0, 59048]: floor(x / 6561) == (x * 20457) >> 27
        const uint32_t ux = static_cast<uint32_t>(x);
        const uint32_t q  = (ux * 20457u) >> 27;
        return ux - q * 6561u;
    }
    static constexpr bool v3_is_i16_type(int tid) noexcept {
        return tid == 11 || tid == 12 || tid == 13;
    }
    static constexpr int v3_group_of_type(int tid) noexcept {
        if (tid == 0 || tid == 1 || tid == 3 || tid == 4 || tid == 14) return 0; // Group A: 5 types, 24 inst
        if (tid == 2 || tid == 5) return 1;                                      // Group B: 2 types, 8 inst
        if (tid == 6 || tid == 7 || tid == 8 || tid == 9 || tid == 10 || tid == 15) return 2; // Group C: 6 types, 22 inst
        return -1; // int16: types 11, 12, 13 (3 types, 10 inst)
    }
    static constexpr int v3_scale_from_shift(uint8_t shift) noexcept {
        return 1024 >> shift; // shift in {4,5,6,7} -> {64,32,16,8}/disc
    }
    static constexpr int v3_scale_per_disc(int tid) noexcept {
        if (tid == 11 || tid == 12 || tid == 13) return 1024;
        if (tid == 0 || tid == 1 || tid == 3 || tid == 4 || tid == 14) return 8;
        return 16;
    }

    // Split uint8_t var states:
    //   v1: 8 S1 types, 30 instances = 183,708
    //   v2: 7 S1 types, 26 instances = 164,025 (CornerCross10 has_var=0)
    //   v3: 5 S1 types, 18 instances = 150,903 (Edge+2X/2C, Center2x4, Diag7+2Corner, Diag6+2C)
    static constexpr int kVarTypes       = (PatternVer == 1) ? 8 : ((PatternVer == 2) ? 7 : 5);
    static constexpr int kVarInsts       = (PatternVer == 1) ? 30 : ((PatternVer == 2) ? 26 : 18);
    static constexpr int kVarStates      = (PatternVer == 1) ? 183708 : ((PatternVer == 2) ? 164025 : 150903);

    static constexpr int kNlHidden       = 4;
    static constexpr int kWeightScaleQ3  = 1024; // 1 disc = 1024 (8 * SCORE_UNIT)
    static constexpr int kVarScaleQ6     = 64;   // 1 disc^2 = 64 units in uint8_t var

    static constexpr int stage_for_ply(int ply) noexcept {
        return EoFmEval::stage_for_ply(ply);
    }

    inline int stage_idx(int ply) const noexcept {
        return (num_stages_ == kMaxStages) ? std::clamp(ply, 0, 59) : stage_for_ply(ply);
    }

    struct alignas(16) PreInvertedState {
        alignas(16) uint16_t base[kNumPatterns]{};
        uint8_t  my_discs  = 0u;
        uint8_t  opp_discs = 0u;
        uint8_t  parity    = 0u;
        uint64_t P         = 0ULL;
        uint64_t O         = 0ULL;
    };

    struct alignas(64) D1EvalCache {
        uint64_t m0_lin_mask;
        int32_t  lin_sum_a;
        int32_t  lin_sum_b;
        int32_t  lin_sum_c;
        int32_t  lin_sum_i16;
        uint16_t m0_fm_mask;
        uint8_t  state;   // 0: empty, 1: move0 stored, 2: repaired to parent d1_st
        uint8_t  fm_mode; // 0: none, 1: fm16, 2: fm8
        alignas(16) int8_t  lin_w8[kNumPatterns];
        alignas(16) int16_t lin_w16[10];
        alignas(16) int16_t fm_s[kFmRank];               // sum of 16 pattern instances only (no fm_bias/globals)
        alignas(16) int8_t  fm_v[kFmNumPatInsts][kFmRank];

        D1EvalCache() noexcept : state(0u) {}
    };

    // v1: Hot linear + L1 nonlinear head placed first; cold split var[] placed last
    struct alignas(64) StageTableV1 {
        int16_t  w[kTotalStates]{};                    // 741,312 B (723.9 KiB)
        int32_t  linear_bias = 0;                      //       4 B
        int16_t  nl_w1[kNlHidden][kNumGroups]{};       //      64 B (Q8: 256 = 1.0)
        int32_t  nl_b1[kNlHidden]{};                   //      16 B (Q8)
        int16_t  nl_w2[kNlHidden]{};                   //       8 B (Q3 per SCReLU unit)
        uint8_t  nl_enabled = 0;                       //       1 B (0 = bypass head)
        uint8_t  hot_pad[35]{};                        // pad hot block to 64B boundary
        uint8_t  var[kVarStates]{};                    // 183,708 B (179.4 KiB, cold at d=1)
        uint8_t  tail_pad[36]{};                       // exact 64-byte multiple
    };
    // v2: Hot linear + surplus[65] + L1 nonlinear head only (916.25 KiB < 1 MiB L2);
    //     cold var[] is separated into VarStageTable.
    struct alignas(64) StageTableV2 {
        int16_t  w[kTotalStates]{};                    // 937,980 B (916.00 KiB)
        int16_t  surplus[kSurplusStates]{};            //     130 B (disc_p = 0..64, Q3)
        int16_t  surplus_pad = 0;                      //       2 B
        int32_t  linear_bias = 0;                      //       4 B
        int16_t  nl_w1[kNlHidden][kNumGroups]{};       //      64 B
        int32_t  nl_b1[kNlHidden]{};                   //      16 B
        int16_t  nl_w2[kNlHidden]{};                   //       8 B
        uint8_t  nl_enabled = 0;                       //       1 B
        uint8_t  tail_pad[35]{};                       // exact 64B multiple -> 938,240 B (916.25 KiB)
    };
    // v3: Mixed int8 (13 x 10-cell = 767,637 B) + int16 (3 x 8-9-cell = 65,610 B)
    //     + surplus[65] + 3 global LUTs + 8-param D4-equivariant 4-quadrant bilinear head
    //     Total: exact 833,664 B (814.125 KiB < 1 MiB L2).
    struct alignas(64) StageTableV3 {
        int8_t   w_i8[kV3NumI8States]{};               // 767,637 B
        uint8_t  pad_i8[3]{};                          //       3 B -> 767,640
        int16_t  w_i16[kV3NumI16States]{};             //  65,610 B -> 833,250
        int16_t  surplus[kSurplusStates]{};            //     130 B -> 833,380
        int16_t  parity_lut[kParityStates]{};          //      32 B -> 833,412
        int16_t  potmob_diff[kPotMobStates]{};         //     130 B -> 833,542
        int16_t  edge_stab_diff[kEdgeStabStates]{};    //      66 B -> 833,608
        int32_t  linear_bias = 0;                      //       4 B -> 833,612
        float    qb_w[kQuadBilinearDim]{};             //      32 B -> 833,644
        uint8_t  qb_enabled = 0;                       //       1 B -> 833,645
        uint8_t  stage_shift_a = 7u;                   //       1 B -> 833,646 (Group A: types 0,1,3,4,14)
        uint8_t  stage_shift_b = 6u;                   //       1 B -> 833,647 (Group B: types 2,5)
        uint8_t  stage_shift_c = 6u;                   //       1 B -> 833,648 (Group C: types 6,7,8,9,10,15)
        uint8_t  tail_pad[16]{};                       //      16 B -> 833,664 (814.125 KiB)
    };
    static_assert(sizeof(StageTableV3) == 833664, "StageTableV3 must be exactly 833,664 bytes (814.125 KiB)");
    static constexpr uint8_t v3_stage_shift_for_type(const StageTableV3& tab, int tid) noexcept {
        const int g = v3_group_of_type(tid);
        if (g == 0) return tab.stage_shift_a;
        if (g == 1) return tab.stage_shift_b;
        if (g == 2) return tab.stage_shift_c;
        return 0u;
    }
    using StageTable = std::conditional_t<PatternVer == 1, StageTableV1,
                       std::conditional_t<PatternVer == 2, StageTableV2, StageTableV3>>;
    static_assert(sizeof(StageTable) % 64 == 0, "P2CoreEvalBase::StageTable must be 64-byte aligned");
    static_assert(sizeof(StageTable) < 960 * 1024, "P2CoreEvalBase::StageTable must fit in 960 KiB (< 1 MiB L2)");

    struct alignas(64) VarStageTable {
        uint8_t  var[kVarStates]{};
        uint8_t  pad[(64u - (static_cast<size_t>(kVarStates) % 64u)) % 64u]{};
    };
    static_assert(sizeof(VarStageTable) % 64 == 0, "P2CoreEvalBase::VarStageTable must be 64-byte aligned");

    template <int Rank>
    struct alignas(64) FoldedFmTableT {
        static constexpr int kRank = Rank;
        int8_t   v_pat[kFmNumTypes][kFmStatesPerType][Rank]{};
        int8_t   v_surplus[kSurplusStates][Rank]{};
        int8_t   v_parity[kParityStates][Rank]{};
        int8_t   v_potmob[kPotMobStates][Rank]{};
        int8_t   v_estab[kEdgeStabStates][Rank]{};
        int16_t  alpha[kMaxStages][Rank]{};
        int16_t  fm_bias[kMaxStages][Rank]{};
        uint8_t  stage_enabled[kMaxStages]{};
        uint8_t  enabled = 0u;
        uint8_t  pad[3]{};
    };
    using FoldedFmTable  = FoldedFmTableT<16>;
    using FoldedFmTable8 = FoldedFmTableT<8>;
    static_assert(sizeof(FoldedFmTable) == 531648 && sizeof(FoldedFmTable) % 64 == 0,
                  "FoldedFmTable(k=16) must be 531,648 bytes (64-byte aligned)");
    static_assert(sizeof(FoldedFmTable8) == 265856 && sizeof(FoldedFmTable8) % 64 == 0,
                  "FoldedFmTable8(k=8) must be 265,856 bytes (64-byte aligned)");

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
        std::array<uint64_t, 64>             sq_pat64_mask{};
        std::array<uint16_t, 64>             sq_fm16_mask{};
        std::array<uint32_t, kNumPatterns>   v3_pat_i8_off{};
        std::array<uint32_t, 10>             v3_pat_i16_off{};
    };

    static const PatternTables& tables() noexcept {
        static const PatternTables tbl = build_tables();
        return tbl;
    }

    static const std::array<std::array<uint16_t, kFmStatesPerType>, kFmNumTypes>& fm_canon8_tables() noexcept {
        static const auto tbls = []() {
            const auto& tbl = tables();
            std::array<std::array<uint16_t, kFmStatesPerType>, kFmNumTypes> out{};
            uint32_t pow3_8[8];
            pow3_8[0] = 1u;
            for (int i = 1; i < 8; ++i) pow3_8[i] = pow3_8[i - 1] * 3u;
            for (int ft = 0; ft < kFmNumTypes; ++ft) {
                const auto& ts = tbl.types[static_cast<size_t>(kFmSrcType[static_cast<size_t>(ft)])];
                uint8_t digits[8]{};
                for (uint32_t s = 0; s < static_cast<uint32_t>(kFmStatesPerType); ++s) {
                    uint32_t tmp = s;
                    for (int i = 0; i < 8; ++i) {
                        digits[i] = static_cast<uint8_t>(tmp % 3u);
                        tmp /= 3u;
                    }
                    uint32_t canon = s;
                    for (int si = 1; si < ts.num_stab; ++si) {
                        uint32_t ps = 0;
                        for (int i = 0; i < 8; ++i) {
                            ps += static_cast<uint32_t>(digits[ts.stab_perms[si][i]]) * pow3_8[i];
                        }
                        if (ps < canon) canon = ps;
                    }
                    out[static_cast<size_t>(ft)][s] = static_cast<uint16_t>(canon);
                }
            }
            return out;
        }();
        return tbls;
    }

    template <int Rank>
    static void symmetrize_folded_fm(FoldedFmTableT<Rank>& fm) {
        static constexpr uint8_t kParityCanon[kParityStates] = {
            0, 1, 1, 3, 1, 5, 3, 7, 1, 3, 5, 7, 3, 7, 7, 15
        };
        const auto& canon8 = fm_canon8_tables();
        std::vector<int32_t> sum(static_cast<size_t>(kFmStatesPerType) * Rank, 0);
        std::vector<uint32_t> cnt(static_cast<size_t>(kFmStatesPerType), 0u);
        for (int ft = 0; ft < kFmNumTypes; ++ft) {
            std::fill(sum.begin(), sum.end(), 0);
            std::fill(cnt.begin(), cnt.end(), 0u);
            for (int s = 0; s < kFmStatesPerType; ++s) {
                const uint16_t c = canon8[static_cast<size_t>(ft)][static_cast<size_t>(s)];
                ++cnt[c];
                for (int f = 0; f < Rank; ++f) {
                    sum[static_cast<size_t>(c) * Rank + f] += fm.v_pat[ft][s][f];
                }
            }
            for (int s = 0; s < kFmStatesPerType; ++s) {
                const uint16_t c = canon8[static_cast<size_t>(ft)][static_cast<size_t>(s)];
                const double inv = 1.0 / static_cast<double>(cnt[c]);
                for (int f = 0; f < Rank; ++f) {
                    const long avg = std::lround(static_cast<double>(sum[static_cast<size_t>(c) * Rank + f]) * inv);
                    fm.v_pat[ft][s][f] = static_cast<int8_t>(std::clamp<long>(avg, -127L, 127L));
                }
            }
        }
        int32_t p_sum[kParityStates][Rank]{};
        uint32_t p_cnt[kParityStates]{};
        for (int m = 0; m < kParityStates; ++m) {
            const uint8_t c = kParityCanon[m];
            ++p_cnt[c];
            for (int f = 0; f < Rank; ++f) p_sum[c][f] += fm.v_parity[m][f];
        }
        for (int m = 0; m < kParityStates; ++m) {
            const uint8_t c = kParityCanon[m];
            const double inv = 1.0 / static_cast<double>(p_cnt[c]);
            for (int f = 0; f < Rank; ++f) {
                const long avg = std::lround(static_cast<double>(p_sum[c][f]) * inv);
                fm.v_parity[m][f] = static_cast<int8_t>(std::clamp<long>(avg, -127L, 127L));
            }
        }
    }

    struct Weights {
        HugePageBuffer<StageTable> stages;
        HugePageBuffer<VarStageTable> var_stages;
        HugePageBuffer<FoldedFmTable> fm_table;
        HugePageBuffer<FoldedFmTable8> fm_table8;

        explicit Weights(int n_stages = kDefaultStages) {
            const int ns = (n_stages == kMaxStages) ? kMaxStages : kDefaultStages;
            stages.assign(static_cast<size_t>(ns), StageTable{});
            if constexpr (PatternVer >= 2) {
                var_stages.assign(static_cast<size_t>(ns), VarStageTable{});
            }
        }

        int num_stages() const noexcept {
            return static_cast<int>(stages.size());
        }

        bool has_folded_fm16() const noexcept {
            return PatternVer == 3 && !fm_table.empty() && fm_table[0].enabled != 0u;
        }

        bool has_folded_fm8() const noexcept {
            return PatternVer == 3 && !fm_table8.empty() && fm_table8[0].enabled != 0u;
        }

        bool has_folded_fm() const noexcept {
            return has_folded_fm16() || has_folded_fm8();
        }

        int fm_rank() const noexcept {
            return has_folded_fm8() ? 8 : (has_folded_fm16() ? 16 : 0);
        }

        size_t memory_bytes() const noexcept {
            if constexpr (PatternVer >= 2) {
                return stages.size() * sizeof(StageTable)
                     + var_stages.size() * sizeof(VarStageTable)
                     + fm_table.size() * sizeof(FoldedFmTable)
                     + fm_table8.size() * sizeof(FoldedFmTable8);
            } else {
                return stages.size() * sizeof(StageTable);
            }
        }

        uint8_t* var_ptr(int st) noexcept {
            if constexpr (PatternVer >= 2) {
                return var_stages[static_cast<size_t>(st)].var;
            } else {
                return stages[static_cast<size_t>(st)].var;
            }
        }

        const uint8_t* var_ptr(int st) const noexcept {
            if constexpr (PatternVer >= 2) {
                return var_stages[static_cast<size_t>(st)].var;
            } else {
                return stages[static_cast<size_t>(st)].var;
            }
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

                const int n_stages = num_stages();
                for (int st = 0; st < n_stages; ++st) {
                    auto& tab = stages[static_cast<size_t>(st)];
                    std::vector<int64_t> w_sum(sc, 0);
                    std::vector<uint32_t> w_cnt(sc, 0);
                    if constexpr (PatternVer == 3) {
                        if (v3_is_i16_type(tid)) {
                            int16_t* wp = tab.w_i16 + kV3I16Off[static_cast<size_t>(tid)];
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
                        } else {
                            int8_t* wp = tab.w_i8 + kV3I8Off[static_cast<size_t>(tid)];
                            for (uint32_t s = 0; s < sc; ++s) {
                                const uint32_t c = d4_canon[s];
                                w_sum[c] += wp[s];
                                w_cnt[c] += 1u;
                            }
                            for (uint32_t s = 0; s < sc; ++s) {
                                const uint32_t c = d4_canon[s];
                                const int64_t avg = std::llround(static_cast<double>(w_sum[c]) / static_cast<double>(w_cnt[c]));
                                wp[s] = static_cast<int8_t>(std::clamp<int64_t>(avg, -127, 127));
                            }
                        }
                    } else {
                        int16_t* wp = tab.w + ts.w_offset;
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
                    }

                    if (ts.has_var) {
                        uint8_t* vp = var_ptr(st) + ts.var_offset;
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
            if constexpr (PatternVer == 3) {
                static constexpr uint8_t kParityCanon[kParityStates] = {
                    0, 1, 1, 3, 1, 5, 3, 7, 1, 3, 5, 7, 3, 7, 7, 15
                };
                const int n_stages = num_stages();
                for (int st = 0; st < n_stages; ++st) {
                    auto& tab = stages[static_cast<size_t>(st)];
                    int64_t p_sum[kParityStates]{};
                    uint32_t p_cnt[kParityStates]{};
                    for (int m = 0; m < kParityStates; ++m) {
                        const uint8_t c = kParityCanon[m];
                        p_sum[c] += tab.parity_lut[m];
                        p_cnt[c] += 1u;
                    }
                    for (int m = 0; m < kParityStates; ++m) {
                        const uint8_t c = kParityCanon[m];
                        const int64_t avg = std::llround(static_cast<double>(p_sum[c]) / static_cast<double>(p_cnt[c]));
                        tab.parity_lut[m] = static_cast<int16_t>(std::clamp<int64_t>(avg, -32767, 32767));
                    }
                }
                if (!fm_table.empty()) {
                    symmetrize_folded_fm(fm_table[0]);
                }
                if (!fm_table8.empty()) {
                    symmetrize_folded_fm(fm_table8[0]);
                }
            }
        }

        bool save(const std::string& path) const {
            const int n_stages = num_stages();
            if (n_stages != kDefaultStages && n_stages != kMaxStages) return false;
            const uint64_t stages_bytes = static_cast<uint64_t>(n_stages) * sizeof(StageTable);
            uint64_t payload = stages_bytes;
            uint64_t csum    = 0xCBF29CE484222325ULL;
            csum = p2core_fnv1a64_update(csum, stages.data(), static_cast<size_t>(stages_bytes));
            if constexpr (PatternVer >= 2) {
                if (static_cast<int>(var_stages.size()) != n_stages) return false;
                const uint64_t var_bytes = static_cast<uint64_t>(n_stages) * sizeof(VarStageTable);
                payload += var_bytes;
                csum = p2core_fnv1a64_update(csum, var_stages.data(), static_cast<size_t>(var_bytes));
            }
            const bool save_fm16 = has_folded_fm16();
            const bool save_fm8  = !save_fm16 && has_folded_fm8();
            if constexpr (PatternVer == 3) {
                if (save_fm16) {
                    payload += sizeof(FoldedFmTable);
                    csum = p2core_fnv1a64_update(csum, fm_table.data(), sizeof(FoldedFmTable));
                } else if (save_fm8) {
                    payload += sizeof(FoldedFmTable8);
                    csum = p2core_fnv1a64_update(csum, fm_table8.data(), sizeof(FoldedFmTable8));
                }
            }

            P2CoreHeader hdr{};
            std::memcpy(hdr.magic, "P2CORE64", 8);
            hdr.version          = static_cast<uint32_t>(PatternVer);
            hdr.num_stages       = static_cast<uint32_t>(n_stages);
            hdr.total_states     = static_cast<uint32_t>(kTotalStates);
            hdr.var_states       = static_cast<uint32_t>(kVarStates);
            hdr.payload_bytes    = payload;
            hdr.checksum_fnv1a64 = csum;
            if constexpr (PatternVer == 3) {
                hdr.reserved[0] |= kV3FlagStageShifts;
                if (save_fm16)     hdr.reserved[0] |= kV3FlagFoldedFm;
                else if (save_fm8) hdr.reserved[0] |= kV3FlagFoldedFm8;
            }

            struct FileCloser {
                void operator()(FILE* f) const noexcept {
                    if (f) std::fclose(f);
                }
            };
            std::unique_ptr<FILE, FileCloser> fp(std::fopen(path.c_str(), "wb"));
            if (!fp) return false;
            bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, fp.get()) == 1) &&
                      (std::fwrite(stages.data(), sizeof(StageTable), static_cast<size_t>(n_stages), fp.get()) == static_cast<size_t>(n_stages));
            if constexpr (PatternVer >= 2) {
                ok = ok && (std::fwrite(var_stages.data(), sizeof(VarStageTable), static_cast<size_t>(n_stages), fp.get()) == static_cast<size_t>(n_stages));
            }
            if constexpr (PatternVer == 3) {
                if (save_fm16) {
                    ok = ok && (std::fwrite(fm_table.data(), sizeof(FoldedFmTable), 1, fp.get()) == 1);
                } else if (save_fm8) {
                    ok = ok && (std::fwrite(fm_table8.data(), sizeof(FoldedFmTable8), 1, fp.get()) == 1);
                }
            }
            return ok;
        }

        bool load(const std::string& path) {
            struct FileCloser {
                void operator()(FILE* f) const noexcept {
                    if (f) std::fclose(f);
                }
            };
            std::unique_ptr<FILE, FileCloser> fp(std::fopen(path.c_str(), "rb"));
            if (!fp) return false;
            P2CoreHeader hdr{};
            if (std::fread(&hdr, sizeof(hdr), 1, fp.get()) != 1) {
                return false;
            }
            if (std::memcmp(hdr.magic, "P2CORE64", 8) != 0 ||
                hdr.version != static_cast<uint32_t>(PatternVer) ||
                (hdr.num_stages != static_cast<uint32_t>(kDefaultStages) &&
                 hdr.num_stages != static_cast<uint32_t>(kMaxStages)) ||
                hdr.total_states != static_cast<uint32_t>(kTotalStates) ||
                hdr.var_states != static_cast<uint32_t>(kVarStates)) {
                return false;
            }
            const bool has_fm16 = (PatternVer == 3) && ((hdr.reserved[0] & kV3FlagFoldedFm) != 0u);
            const bool has_fm8  = (PatternVer == 3) && ((hdr.reserved[0] & kV3FlagFoldedFm8) != 0u);
            if (has_fm16 && has_fm8) return false;
            const uint64_t stages_bytes = static_cast<uint64_t>(hdr.num_stages) * sizeof(StageTable);
            uint64_t expected_payload = stages_bytes;
            if constexpr (PatternVer >= 2) {
                expected_payload += static_cast<uint64_t>(hdr.num_stages) * sizeof(VarStageTable);
            }
            if constexpr (PatternVer == 3) {
                if (has_fm16)     expected_payload += sizeof(FoldedFmTable);
                else if (has_fm8) expected_payload += sizeof(FoldedFmTable8);
            }
            if (hdr.payload_bytes != expected_payload) {
                return false;
            }
            HugePageBuffer<StageTable> tmp(static_cast<size_t>(hdr.num_stages));
            if (std::fread(tmp.data(), sizeof(StageTable), static_cast<size_t>(hdr.num_stages), fp.get()) != static_cast<size_t>(hdr.num_stages)) {
                return false;
            }
            uint64_t csum = 0xCBF29CE484222325ULL;
            csum = p2core_fnv1a64_update(csum, tmp.data(), static_cast<size_t>(stages_bytes));
            if constexpr (PatternVer >= 2) {
                HugePageBuffer<VarStageTable> tmp_v(static_cast<size_t>(hdr.num_stages));
                if (std::fread(tmp_v.data(), sizeof(VarStageTable), static_cast<size_t>(hdr.num_stages), fp.get()) != static_cast<size_t>(hdr.num_stages)) {
                    return false;
                }
                const uint64_t var_bytes = static_cast<uint64_t>(hdr.num_stages) * sizeof(VarStageTable);
                csum = p2core_fnv1a64_update(csum, tmp_v.data(), static_cast<size_t>(var_bytes));

                HugePageBuffer<FoldedFmTable> tmp_fm16;
                HugePageBuffer<FoldedFmTable8> tmp_fm8;
                if constexpr (PatternVer == 3) {
                    if (has_fm16) {
                        tmp_fm16.resize(1);
                        if (std::fread(tmp_fm16.data(), sizeof(FoldedFmTable), 1, fp.get()) != 1) {
                            return false;
                        }
                        csum = p2core_fnv1a64_update(csum, tmp_fm16.data(), sizeof(FoldedFmTable));
                    } else if (has_fm8) {
                        tmp_fm8.resize(1);
                        if (std::fread(tmp_fm8.data(), sizeof(FoldedFmTable8), 1, fp.get()) != 1) {
                            return false;
                        }
                        csum = p2core_fnv1a64_update(csum, tmp_fm8.data(), sizeof(FoldedFmTable8));
                    }
                }
                fp.reset();
                if (csum != hdr.checksum_fnv1a64) return false;
                if constexpr (PatternVer == 3) {
                    if ((hdr.reserved[0] & kV3FlagStageShifts) == 0u) {
                        for (size_t st = 0; st < static_cast<size_t>(hdr.num_stages); ++st) {
                            tmp[st].stage_shift_a = 7u;
                            tmp[st].stage_shift_b = 6u;
                            tmp[st].stage_shift_c = 6u;
                        }
                    } else {
                        for (size_t st = 0; st < static_cast<size_t>(hdr.num_stages); ++st) {
                            const uint8_t sa = tmp[st].stage_shift_a;
                            const uint8_t sb = tmp[st].stage_shift_b;
                            const uint8_t sc = tmp[st].stage_shift_c;
                            if (sa < 4u || sa > 7u || sb < 4u || sb > 7u || sc < 4u || sc > 7u) {
                                return false;
                            }
                        }
                    }
                    for (size_t st = 0; st < static_cast<size_t>(hdr.num_stages); ++st) {
                        for (int j = 0; j < kQuadBilinearDim; ++j) {
                            if (!std::isfinite(tmp[st].qb_w[j])) return false;
                        }
                    }
                    auto validate_fm = [](const auto& fm) noexcept -> bool {
                        for (int st = 0; st < kMaxStages; ++st) {
                            for (int f = 0; f < fm.kRank; ++f) {
                                if (fm.alpha[st][f] < -4096 || fm.alpha[st][f] > 4096) return false;
                                if (fm.fm_bias[st][f] < -1024 || fm.fm_bias[st][f] > 1024) return false;
                            }
                        }
                        return true;
                    };
                    if (has_fm16 && !validate_fm(tmp_fm16[0])) return false;
                    if (has_fm8  && !validate_fm(tmp_fm8[0]))  return false;
                }
                stages     = std::move(tmp);
                var_stages = std::move(tmp_v);
                if (has_fm16) {
                    fm_table = std::move(tmp_fm16);
                    fm_table8.clear();
                } else if (has_fm8) {
                    fm_table8 = std::move(tmp_fm8);
                    fm_table.clear();
                } else {
                    fm_table.clear();
                    fm_table8.clear();
                }
            } else {
                fp.reset();
                if (csum != hdr.checksum_fnv1a64) return false;
                stages = std::move(tmp);
                fm_table.clear();
                fm_table8.clear();
            }
            return true;
        }
    };

    // Convert existing EoFmEval::Weights (12 shared pattern types) into P2CoreEval::Weights
    // for zero-training warm-start & direct speed/accuracy A/B benchmarking.
    template <int V = PatternVer, std::enable_if_t<V == 1, int> = 0>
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

    explicit P2CoreEvalBase(std::shared_ptr<const Weights> weights = nullptr,
                        bool use_nl_head = true,
                        bool use_sigma   = true)
        : weights_(weights ? std::move(weights) : std::make_shared<Weights>()),
          num_stages_(static_cast<int>(weights_->stages.size())),
          use_nl_head_(use_nl_head),
          use_sigma_(use_sigma) {
        reset(0ULL, 0ULL);
    }

    void set_use_nl_head(bool v) noexcept { use_nl_head_ = v; }
    void set_use_sigma(bool v) noexcept   { use_sigma_   = v; }
    bool use_nl_head() const noexcept     { return use_nl_head_; }
    bool use_sigma() const noexcept       { return use_sigma_; }
    const std::shared_ptr<const Weights>& weights() const noexcept { return weights_; }

    // -------------------------------------------------------------------------
    // Phase E20 / E22-B Global Features (strictly D4-invariant, O(1) GPR / NEON)
    // -------------------------------------------------------------------------
    // Dedicated clockwise quadrant bit table (TL=1, TR=2, BR=4, BL=8).
    // NEVER confuse with endgame.hpp's raster-order QUADRANT_BIT!
    static constexpr std::array<uint8_t, 64> make_eval_clock_quad_bit() noexcept {
        std::array<uint8_t, 64> a{};
        for (int sq = 0; sq < 64; ++sq) {
            const int r = sq >> 3, c = sq & 7;
            a[static_cast<size_t>(sq)] = (r < 4) ? ((c < 4) ? 1u : 2u) : ((c >= 4) ? 4u : 8u);
        }
        return a;
    }
    static inline constexpr std::array<uint8_t, 64> kEvalClockQuadBit = make_eval_clock_quad_bit();

    // A/B switch on ARM64: false = Variant II (1 KiB corner-pre-subtracted L1D LUT),
    // true = Variant IV (zero-LUT NEON 8-edge Kogge-Stone prefix/suffix).
    static inline constexpr bool kZeroLutEdgeStab = false;

    // 0-popcount 9-instruction pure-GPR clockwise 4-quadrant parity mask
    __attribute__((always_inline)) static inline uint8_t quad_parity_mask(uint64_t P, uint64_t O) noexcept {
        uint64_t x = ~(P | O);
        x ^= (x >> 16);
        x ^= (x >> 8);
        x ^= (x >> 2);
        x ^= (x >> 1);
        return static_cast<uint8_t>((x & 1ULL) | ((x >> 3) & 2ULL) | ((x >> 34) & 4ULL) | ((x >> 29) & 8ULL));
    }

    // 1 KiB L1D-resident pre-composed & corner-pre-subtracted edge stability LUTs (Variant II)
    struct alignas(64) EdgeStabDiffLuts {
        uint8_t stab_pop8[256]{};
        uint8_t stab_pop8_nc[256]{};
        uint8_t pop8[256]{};
        uint8_t pop8_nc[256]{};
    };

    static inline const EdgeStabDiffLuts& edge_stab_diff_luts() noexcept {
        static const EdgeStabDiffLuts luts = []() {
            EdgeStabDiffLuts t{};
            for (int m = 0; m < 256; ++m) {
                uint8_t pre = 0u;
                for (int i = 0; i < 8 && ((m >> i) & 1); ++i) pre |= static_cast<uint8_t>(1u << i);
                uint8_t suf = 0u;
                for (int i = 7; i >= 0 && ((m >> i) & 1); --i) suf |= static_cast<uint8_t>(1u << i);
                const uint8_t p8 = static_cast<uint8_t>(__builtin_popcount(static_cast<unsigned>(m)));
                const uint8_t sp = static_cast<uint8_t>(__builtin_popcount(static_cast<unsigned>(pre | suf)));
                const uint8_t cbits = static_cast<uint8_t>((m & 1) + (m >> 7));
                t.stab_pop8[m]    = sp;
                t.stab_pop8_nc[m] = static_cast<uint8_t>(sp - cbits);
                t.pop8[m]         = p8;
                t.pop8_nc[m]      = static_cast<uint8_t>(p8 - cbits);
            }
            return t;
        }();
        return luts;
    }

#if defined(__ARM_NEON) || defined(__aarch64__)
    __attribute__((always_inline)) static inline void compute_pot_and_estab_idx_neon(
        uint64_t P, uint64_t O, uint8_t& out_pot_idx, uint8_t& out_stab_idx) noexcept {
        const uint64x2_t vPO  = vcombine_u64(vcreate_u64(P), vcreate_u64(O));
        const uint64x2_t vOP  = vextq_u64(vPO, vPO, 1);
        const uint64x2_t vEmp = vreinterpretq_u64_u8(vmvnq_u8(vreinterpretq_u8_u64(vorrq_u64(vPO, vOP))));

        // Separable 2-stage dilation for {pot_P, pot_O} simultaneously
        const uint64x2_t kNoH = vdupq_n_u64(0x7F7F7F7F7F7F7F7FULL);
        const uint64x2_t kNoA = vdupq_n_u64(0xFEFEFEFEFEFEFEFEULL);
        const uint64x2_t vh   = vorrq_u64(vOP, vorrq_u64(vshlq_n_u64(vandq_u64(vOP, kNoH), 1),
                                                         vshrq_n_u64(vandq_u64(vOP, kNoA), 1)));
        const uint64x2_t vPot = vandq_u64(vorrq_u64(vh, vorrq_u64(vshlq_n_u64(vh, 8), vshrq_n_u64(vh, 8))), vEmp);
        const uint8x16_t pcnt = vcntq_u8(vreinterpretq_u8_u64(vPot));
        const int8x8_t   pdiff = vsub_s8(vreinterpret_s8_u8(vget_low_u8(pcnt)),
                                         vreinterpret_s8_u8(vget_high_u8(pcnt)));
        const int d_pot = static_cast<int>(vaddv_s8(pdiff));
        out_pot_idx = static_cast<uint8_t>(std::clamp(d_pot + 32, 0, 64));

        // Zero-multiply 3-shift column pack for col0 (byte 0 / 8) and col7 (byte 7 / 15)
        uint64x2_t vc0 = vandq_u64(vPO, vdupq_n_u64(0x0101010101010101ULL));
        vc0 = vorrq_u64(vc0, vshrq_n_u64(vc0, 7));
        vc0 = vorrq_u64(vc0, vshrq_n_u64(vc0, 14));
        vc0 = vorrq_u64(vc0, vshrq_n_u64(vc0, 28));

        uint64x2_t vc7 = vandq_u64(vPO, vdupq_n_u64(0x8080808080808080ULL));
        vc7 = vorrq_u64(vc7, vshlq_n_u64(vc7, 7));
        vc7 = vorrq_u64(vc7, vshlq_n_u64(vc7, 14));
        vc7 = vorrq_u64(vc7, vshlq_n_u64(vc7, 28));

        if constexpr (kZeroLutEdgeStab) {
            static constexpr uint8_t kSelC0Arr[16] = {
                0xFFu, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
                0xFFu, 0u, 0u, 0u, 0u, 0u, 0u, 0u
            };
            static constexpr uint8_t kIdxArr[8] = {0u, 7u, 16u, 23u, 8u, 15u, 24u, 31u};
            const uint8x16_t vCols = vbslq_u8(vld1q_u8(kSelC0Arr),
                                              vreinterpretq_u8_u64(vc0),
                                              vreinterpretq_u8_u64(vc7));
            const uint8x16x2_t tbl2 = {{vreinterpretq_u8_u64(vPO), vCols}};
            const uint8x8_t e8 = vqtbl2_u8(tbl2, vld1_u8(kIdxArr));

            // Variant IV: Zero-LUT 8-edge simultaneous Kogge-Stone prefix/suffix
            const uint8x8_t p1  = vand_u8(e8, vorr_u8(vshl_n_u8(e8, 1), vdup_n_u8(0x01u)));
            const uint8x8_t p2  = vand_u8(p1, vorr_u8(vshl_n_u8(p1, 2), vdup_n_u8(0x03u)));
            const uint8x8_t pre = vand_u8(p2, vorr_u8(vshl_n_u8(p2, 4), vdup_n_u8(0x0Fu)));

            const uint8x8_t s1  = vand_u8(e8, vorr_u8(vshr_n_u8(e8, 1), vdup_n_u8(0x80u)));
            const uint8x8_t s2  = vand_u8(s1, vorr_u8(vshr_n_u8(s1, 2), vdup_n_u8(0xC0u)));
            const uint8x8_t suf = vand_u8(s2, vorr_u8(vshr_n_u8(s2, 4), vdup_n_u8(0xF0u)));

            const uint8x8_t e8_swap = vext_u8(e8, e8, 4);
            const uint8x8_t full    = vceq_u8(vorr_u8(e8, e8_swap), vdup_n_u8(0xFFu));
            static constexpr uint8_t kNoCornerMask[8] = {
                0x7Eu, 0x7Eu, 0xFFu, 0xFFu, 0x7Eu, 0x7Eu, 0xFFu, 0xFFu
            };
            const uint8x8_t stab = vand_u8(vbsl_u8(full, e8, vorr_u8(pre, suf)), vld1_u8(kNoCornerMask));
            const uint8x8_t scnt = vcnt_u8(stab);
            const int8x8_t  diff = vsub_s8(vreinterpret_s8_u8(scnt),
                                           vreinterpret_s8_u8(vext_u8(scnt, scnt, 4)));
            const int8x8_t  sum2 = vpadd_s8(diff, diff);
            const int8x8_t  sum4 = vpadd_s8(sum2, sum2);
            const int d_stab = static_cast<int>(vget_lane_s8(sum4, 0));
            out_stab_idx = static_cast<uint8_t>(std::clamp(d_stab + 16, 0, 32));
        } else {
            // Variant II: 1 KiB corner-pre-subtracted L1D LUT (direct GPR top/bot + vc0/vc7 lft/rgt + CSEL)
            const auto& luts = edge_stab_diff_luts();
            const uint8_t p_top = static_cast<uint8_t>(P);
            const uint8_t p_bot = static_cast<uint8_t>(P >> 56);
            const uint8_t o_top = static_cast<uint8_t>(O);
            const uint8_t o_bot = static_cast<uint8_t>(O >> 56);
            const uint8_t p_lft = static_cast<uint8_t>(vgetq_lane_u8(vreinterpretq_u8_u64(vc0), 0));
            const uint8_t o_lft = static_cast<uint8_t>(vgetq_lane_u8(vreinterpretq_u8_u64(vc0), 8));
            const uint8_t p_rgt = static_cast<uint8_t>(vgetq_lane_u8(vreinterpretq_u8_u64(vc7), 7));
            const uint8_t o_rgt = static_cast<uint8_t>(vgetq_lane_u8(vreinterpretq_u8_u64(vc7), 15));

            const int f_top = (static_cast<int>(luts.pop8_nc[p_top]) << 1) - 6;
            const int o_top_d = static_cast<int>(luts.stab_pop8_nc[p_top]) - static_cast<int>(luts.stab_pop8_nc[o_top]);
            const int f_bot = (static_cast<int>(luts.pop8_nc[p_bot]) << 1) - 6;
            const int o_bot_d = static_cast<int>(luts.stab_pop8_nc[p_bot]) - static_cast<int>(luts.stab_pop8_nc[o_bot]);
            const int f_lft = (static_cast<int>(luts.pop8[p_lft]) << 1) - 8;
            const int o_lft_d = static_cast<int>(luts.stab_pop8[p_lft]) - static_cast<int>(luts.stab_pop8[o_lft]);
            const int f_rgt = (static_cast<int>(luts.pop8[p_rgt]) << 1) - 8;
            const int o_rgt_d = static_cast<int>(luts.stab_pop8[p_rgt]) - static_cast<int>(luts.stab_pop8[o_rgt]);
            const int d = ((static_cast<uint8_t>(p_top | o_top) == 0xFFu) ? f_top : o_top_d)
                        + ((static_cast<uint8_t>(p_bot | o_bot) == 0xFFu) ? f_bot : o_bot_d)
                        + ((static_cast<uint8_t>(p_lft | o_lft) == 0xFFu) ? f_lft : o_lft_d)
                        + ((static_cast<uint8_t>(p_rgt | o_rgt) == 0xFFu) ? f_rgt : o_rgt_d);
            out_stab_idx = static_cast<uint8_t>(std::clamp(d + 16, 0, 32));
        }
    }
#endif

    __attribute__((always_inline)) static inline void compute_pot_and_estab_idx_scalar(
        uint64_t P, uint64_t O, uint8_t& out_pot_idx, uint8_t& out_stab_idx) noexcept {
        constexpr uint64_t kNoH = 0x7F7F7F7F7F7F7F7FULL;
        constexpr uint64_t kNoA = 0xFEFEFEFEFEFEFEFEULL;
        const uint64_t emp = ~(P | O);

        // Separable 2-stage dilation for {pot_P, pot_O}
        const uint64_t vh_o  = O | ((O & kNoH) << 1) | ((O & kNoA) >> 1);
        const uint64_t pot_P = (vh_o | (vh_o << 8) | (vh_o >> 8)) & emp;
        const uint64_t vh_p  = P | ((P & kNoH) << 1) | ((P & kNoA) >> 1);
        const uint64_t pot_O = (vh_p | (vh_p << 8) | (vh_p >> 8)) & emp;
        const int d_pot = bb::popcount(pot_P) - bb::popcount(pot_O);
        out_pot_idx = static_cast<uint8_t>(std::clamp(d_pot + 32, 0, 64));

        // Zero-multiply 3-shift column pack + 1 KiB corner-pre-subtracted LUT (Variant II)
        auto pack_c0 = [](uint64_t x) noexcept -> uint8_t {
            uint64_t c = x & 0x0101010101010101ULL;
            c |= (c >> 7);
            c |= (c >> 14);
            c |= (c >> 28);
            return static_cast<uint8_t>(c);
        };
        auto pack_c7 = [](uint64_t x) noexcept -> uint8_t {
            uint64_t c = x & 0x8080808080808080ULL;
            c |= (c << 7);
            c |= (c << 14);
            c |= (c << 28);
            return static_cast<uint8_t>(c >> 56);
        };
        const auto& luts = edge_stab_diff_luts();
        const uint8_t p_top = static_cast<uint8_t>(P);
        const uint8_t o_top = static_cast<uint8_t>(O);
        const uint8_t p_bot = static_cast<uint8_t>(P >> 56);
        const uint8_t o_bot = static_cast<uint8_t>(O >> 56);
        const uint8_t p_lft = pack_c0(P);
        const uint8_t o_lft = pack_c0(O);
        const uint8_t p_rgt = pack_c7(P);
        const uint8_t o_rgt = pack_c7(O);

        int d = 0;
        d += (static_cast<uint8_t>(p_top | o_top) == 0xFFu)
            ? ((static_cast<int>(luts.pop8_nc[p_top]) << 1) - 6)
            : (static_cast<int>(luts.stab_pop8_nc[p_top]) - static_cast<int>(luts.stab_pop8_nc[o_top]));
        d += (static_cast<uint8_t>(p_bot | o_bot) == 0xFFu)
            ? ((static_cast<int>(luts.pop8_nc[p_bot]) << 1) - 6)
            : (static_cast<int>(luts.stab_pop8_nc[p_bot]) - static_cast<int>(luts.stab_pop8_nc[o_bot]));
        d += (static_cast<uint8_t>(p_lft | o_lft) == 0xFFu)
            ? ((static_cast<int>(luts.pop8[p_lft]) << 1) - 8)
            : (static_cast<int>(luts.stab_pop8[p_lft]) - static_cast<int>(luts.stab_pop8[o_lft]));
        d += (static_cast<uint8_t>(p_rgt | o_rgt) == 0xFFu)
            ? ((static_cast<int>(luts.pop8[p_rgt]) << 1) - 8)
            : (static_cast<int>(luts.stab_pop8[p_rgt]) - static_cast<int>(luts.stab_pop8[o_rgt]));
        out_stab_idx = static_cast<uint8_t>(std::clamp(d + 16, 0, 32));
    }

    static inline uint8_t potmob_diff_idx(uint64_t P, uint64_t O) noexcept {
        uint8_t pot_idx = 32u, stab_idx = 16u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        compute_pot_and_estab_idx_neon(P, O, pot_idx, stab_idx);
#else
        compute_pot_and_estab_idx_scalar(P, O, pot_idx, stab_idx);
#endif
        (void)stab_idx;
        return pot_idx;
    }

    static inline uint8_t edge_stab_diff_idx(uint64_t P, uint64_t O) noexcept {
        uint8_t pot_idx = 32u, stab_idx = 16u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        compute_pot_and_estab_idx_neon(P, O, pot_idx, stab_idx);
#else
        compute_pot_and_estab_idx_scalar(P, O, pot_idx, stab_idx);
#endif
        (void)pot_idx;
        return stab_idx;
    }

    // D4-equivariant 4-quadrant bilinear feature vector f[0..7] (computed in exact dyadic double
    // so sums over q=0..3 are 100% associative and bit-exact across all 8 D4 symmetries).
    static inline void compute_quad_bilinear_features(const StageTableV3& tab,
                                                      const uint16_t eff[kNumPatterns],
                                                      uint8_t pmask,
                                                      uint8_t disc_p,
                                                      uint8_t disc_o,
                                                      double out_f[kQuadBilinearDim]) noexcept {
        const int8_t*  w8  = tab.w_i8;
        const int16_t* w16 = tab.w_i16;
        const double sA = static_cast<double>(1u << tab.stage_shift_a) / 1024.0;
        const double sB = static_cast<double>(1u << tab.stage_shift_b) / 1024.0;
        const double sC = static_cast<double>(1u << tab.stage_shift_c) / 1024.0;

        double e_side[4];
        for (int s = 0; s < 4; ++s) {
            const int32_t sum8 =
                static_cast<int32_t>(w8[kV3I8Off[0]  + eff[0  + s]]) +
                static_cast<int32_t>(w8[kV3I8Off[1]  + eff[4  + s]]) +
                static_cast<int32_t>(w8[kV3I8Off[14] + eff[56 + s]]);
            e_side[s] = static_cast<double>(sum8) * sA;
        }

        double vc[4], ve[4], vi[4], vp[4];
        const double d7_main = static_cast<double>(
            static_cast<int32_t>(w16[kV3I16Off[12] + eff[48]]) +
            static_cast<int32_t>(w16[kV3I16Off[12] + eff[50]])) * (0.5 / 1024.0);
        const double d7_anti = static_cast<double>(
            static_cast<int32_t>(w16[kV3I16Off[12] + eff[49]]) +
            static_cast<int32_t>(w16[kV3I16Off[12] + eff[51]])) * (0.5 / 1024.0);

        for (int q = 0; q < 4; ++q) {
            const int q_prev = (q + 3) & 3;
            const int32_t c8 =
                static_cast<int32_t>(w8[kV3I8Off[3] + eff[12 + q]]) +
                static_cast<int32_t>(w8[kV3I8Off[4] + eff[16 + q]]) +
                static_cast<int32_t>(w8[kV3I8Off[4] + eff[20 + q_prev]]);
            const int32_t c16 =
                static_cast<int32_t>(w8[kV3I8Off[2] + eff[8  + q]]) +
                static_cast<int32_t>(w8[kV3I8Off[5] + eff[24 + q]]);
            vc[q] = std::clamp(static_cast<double>(c8) * sA + static_cast<double>(c16) * sB, -16.0, 16.0);
            ve[q] = std::clamp(0.5 * (e_side[q] + e_side[q_prev]), -16.0, 16.0);
            const double in_val = static_cast<double>(w8[kV3I8Off[6] + eff[28 + q]]) * sC
                                + ((q & 1) ? d7_anti : d7_main);
            vi[q] = std::clamp(in_val, -16.0, 16.0);
            vp[q] = ((pmask >> q) & 1u) ? 1.0 : -1.0;
        }

        const double m_ctx = static_cast<double>(static_cast<int>(disc_p) - static_cast<int>(disc_o)) * 0.0625;
        out_f[0] = 0.25 * (vc[0] * ve[0] + vc[1] * ve[1] + vc[2] * ve[2] + vc[3] * ve[3]);
        out_f[1] = 0.25 * (vc[0] * vi[0] + vc[1] * vi[1] + vc[2] * vi[2] + vc[3] * vi[3]);
        out_f[2] = 0.25 * (ve[0] * vi[0] + ve[1] * vi[1] + ve[2] * vi[2] + ve[3] * vi[3]);
        out_f[3] = 0.25 * (vc[0] * vp[0] + vc[1] * vp[1] + vc[2] * vp[2] + vc[3] * vp[3]);
        out_f[4] = 0.25 * (ve[0] * vp[0] + ve[1] * vp[1] + ve[2] * vp[2] + ve[3] * vp[3]);
        out_f[5] = 0.25 * (vc[0] * vc[1] + vc[1] * vc[2] + vc[2] * vc[3] + vc[3] * vc[0]);
        out_f[6] = 0.50 * (vc[0] * vc[2] + vc[1] * vc[3]);
        out_f[7] = 0.25 * (vc[0] + vc[1] + vc[2] + vc[3]) * m_ctx;
    }

    static inline int32_t eval_quad_bilinear_q3(const StageTableV3& tab,
                                                const uint16_t eff[kNumPatterns],
                                                uint8_t pmask,
                                                uint8_t disc_p,
                                                uint8_t disc_o) noexcept {
        double f[kQuadBilinearDim];
        compute_quad_bilinear_features(tab, eff, pmask, disc_p, disc_o, f);
        double res = 0.0;
        for (int i = 0; i < kQuadBilinearDim; ++i) {
            res += static_cast<double>(tab.qb_w[i]) * f[i];
        }
        res = std::clamp(res, -12.0, 12.0);
        return static_cast<int32_t>(std::lround(res * 1024.0));
    }

    template <int Rank>
    static inline int32_t eval_folded_fm_q3_from_eff(const FoldedFmTableT<Rank>& fm,
                                                      int st,
                                                      const uint16_t eff[kNumPatterns],
                                                      uint8_t disc_p,
                                                      uint8_t pmask,
                                                      uint8_t pot_idx,
                                                      uint8_t stab_idx) noexcept {
        if (fm.stage_enabled[st] == 0u) return 0;
        int16_t S[Rank];
        for (int f = 0; f < Rank; ++f) S[f] = fm.fm_bias[st][f];

        auto add_vec = [&](const int8_t* ptr) noexcept {
            for (int f = 0; f < Rank; ++f) S[f] = static_cast<int16_t>(S[f] + ptr[f]);
        };
        for (int p = 0;  p < 4;  ++p) add_vec(fm.v_pat[0][fast_mod_6561(eff[p])]);
        for (int p = 12; p < 16; ++p) add_vec(fm.v_pat[1][fast_mod_6561(eff[p])]);
        for (int p = 32; p < 36; ++p) add_vec(fm.v_pat[2][fast_mod_6561(eff[p])]);
        for (int p = 44; p < 46; ++p) add_vec(fm.v_pat[3][fast_mod_6561(eff[p])]);
        for (int p = 46; p < 48; ++p) add_vec(fm.v_pat[4][eff[p]]);
        add_vec(fm.v_surplus[disc_p]);
        add_vec(fm.v_parity[pmask]);
        add_vec(fm.v_potmob[pot_idx]);
        add_vec(fm.v_estab[stab_idx]);

        int32_t dot = 0;
        for (int f = 0; f < Rank; ++f) {
            const int32_t sc   = std::clamp<int32_t>(S[f], -1024, 1024);
            const int16_t sq_q = static_cast<int16_t>(std::min<int32_t>((sc * sc + 16) >> 5, 32767));
            dot += static_cast<int32_t>(fm.alpha[st][f]) * static_cast<int32_t>(sq_q);
        }
        return asr32<8>(dot + 128);
    }

    void reset(uint64_t P, uint64_t O) noexcept {
        sp_ = 0;
        overflow_depth_ = 0;
        EvalFrame& cur = stack_[0];
        cur.stm = 0u;
        if constexpr (kHasSurplus) {
            cur.p_cnt = static_cast<uint8_t>(bb::popcount(P));
            cur.o_cnt = static_cast<uint8_t>(bb::popcount(O));
        } else {
            cur.p_cnt = 0u;
            cur.o_cnt = 0u;
        }
        if constexpr (kHasGlobalFeats) {
            cur.cur_P  = P;
            cur.cur_O  = O;
            cur.parity = quad_parity_mask(P, O);
        }
        const auto& tbl = tables();
        for (int p = 0; p < kNumPatterns; ++p) {
            cur.idx[p] = static_cast<uint16_t>(tbl.pats[static_cast<size_t>(p)].empty_idx);
        }
        uint64_t m = P;
        while (m) {
            const int sq = __builtin_ctzll(m);
            m &= (m - 1ULL);
            const uint8_t cnt = tbl.sq_count[static_cast<size_t>(sq)];
            const auto& lst   = tbl.sq_updates[static_cast<size_t>(sq)];
            for (uint8_t i = 0; i < cnt; ++i) {
                cur.idx[lst[i].pat] = static_cast<uint16_t>(cur.idx[lst[i].pat] - lst[i].pow3);
            }
        }
        m = O;
        while (m) {
            const int sq = __builtin_ctzll(m);
            m &= (m - 1ULL);
            const uint8_t cnt = tbl.sq_count[static_cast<size_t>(sq)];
            const auto& lst   = tbl.sq_updates[static_cast<size_t>(sq)];
            for (uint8_t i = 0; i < cnt; ++i) {
                cur.idx[lst[i].pat] = static_cast<uint16_t>(cur.idx[lst[i].pat] + lst[i].pow3);
            }
        }
    }

    void make_move(uint64_t /*P*/, uint64_t /*O*/, int sq, uint64_t flipped) noexcept {
        assert(sp_ + 1 < kMaxStackDepth);
        if (__builtin_expect(sp_ + 1 >= kMaxStackDepth, 0)) {
            ++overflow_depth_;
            return;
        }
        const EvalFrame& src = stack_[sp_];
        EvalFrame& dst = stack_[sp_ + 1];
        uint8_t nf = 0u;
        apply_move_delta_copy(src.idx, dst.idx, sq, flipped, src.stm != 0u, nf);
        dst.stm = src.stm ^ 1u;
        if constexpr (kHasSurplus) {
            dst.p_cnt = static_cast<uint8_t>(src.o_cnt - nf);
            dst.o_cnt = static_cast<uint8_t>(src.p_cnt + 1u + nf);
        }
        if constexpr (kHasGlobalFeats) {
            dst.cur_P  = src.cur_O ^ flipped;
            dst.cur_O  = src.cur_P | (1ULL << sq) | flipped;
            dst.parity = static_cast<uint8_t>(src.parity ^ kEvalClockQuadBit[static_cast<size_t>(sq)]);
        }
        ++sp_;
    }

    void unmake_move(uint64_t /*P*/, uint64_t /*O*/, int /*sq*/, uint64_t /*flipped*/) noexcept {
        if (__builtin_expect(overflow_depth_ > 0, 0)) {
            --overflow_depth_;
            return;
        }
        if (sp_ > 0) --sp_;
    }

    void make_pass() noexcept {
        assert(sp_ + 1 < kMaxStackDepth);
        if (__builtin_expect(sp_ + 1 >= kMaxStackDepth, 0)) {
            ++overflow_depth_;
            return;
        }
        const EvalFrame& src = stack_[sp_];
        EvalFrame& dst = stack_[sp_ + 1];
#if defined(__ARM_NEON) || defined(__aarch64__)
        for (int k = 0; k < kNumNeonRegs; ++k) {
            vst1q_u16(dst.idx + k * 8, vld1q_u16(src.idx + k * 8));
        }
#else
        std::memcpy(dst.idx, src.idx, sizeof(src.idx));
#endif
        dst.stm = src.stm ^ 1u;
        if constexpr (kHasSurplus) {
            dst.p_cnt = src.o_cnt;
            dst.o_cnt = src.p_cnt;
        }
        if constexpr (kHasGlobalFeats) {
            dst.cur_P  = src.cur_O;
            dst.cur_O  = src.cur_P;
            dst.parity = src.parity;
        }
        ++sp_;
    }

    void unmake_pass() noexcept {
        if (__builtin_expect(overflow_depth_ > 0, 0)) {
            --overflow_depth_;
            return;
        }
        if (sp_ > 0) --sp_;
    }

    void prepare_d1_state(PreInvertedState& st) const noexcept {
        const EvalFrame& cur = stack_[sp_];
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (cur.stm == 0u) {
            const uint16_t* mp = tables().max_idx_arr.data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                vst1q_u16(st.base + off, vsubq_u16(vld1q_u16(mp + off), vld1q_u16(cur.idx + off)));
            }
        } else {
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                vst1q_u16(st.base + off, vld1q_u16(cur.idx + off));
            }
        }
#else
        if (cur.stm == 0u) {
            const auto& mp = tables().max_idx_arr;
            for (int p = 0; p < kNumPatterns; ++p) {
                st.base[p] = static_cast<uint16_t>(mp[p] - cur.idx[p]);
            }
        } else {
            std::memcpy(st.base, cur.idx, sizeof(cur.idx));
        }
#endif
        if constexpr (kHasSurplus) {
            st.my_discs  = cur.p_cnt;
            st.opp_discs = cur.o_cnt;
        }
        if constexpr (kHasGlobalFeats) {
            st.P      = cur.cur_P;
            st.O      = cur.cur_O;
            st.parity = cur.parity;
        }
    }

    // Capture current side-to-move effective indices E2 for zero-make d=2 -> d=1 chaining.
    void prepare_d2_state(PreInvertedState& e2) const noexcept {
        const EvalFrame& cur = stack_[sp_];
        compute_current_eff(e2.base);
        if constexpr (kHasSurplus) {
            e2.my_discs  = cur.p_cnt;
            e2.opp_discs = cur.o_cnt;
        }
        if constexpr (kHasGlobalFeats) {
            e2.P      = cur.cur_P;
            e2.O      = cur.cur_O;
            e2.parity = cur.parity;
        }
    }

    // Compute d=1 pre-inverted state directly from d=2 state:
    //   d1_out.base = E2 - delta_pow3[sq] - sum_{f in flipped} delta_pow3_x2[f]
    // Bit-exact match with make_move(P, O, sq, flipped) + prepare_d1_state(d1_out).
    void compute_d2_to_d1_state(const PreInvertedState& e2, int sq, uint64_t flipped,
                                PreInvertedState& d1_out) const noexcept {
        uint8_t nf = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t v[kNumNeonRegs];
        compute_d2_to_d1_regs(e2, sq, flipped, v, nf);
        for (int k = 0; k < kNumNeonRegs; ++k) {
            vst1q_u16(d1_out.base + k * 8, v[k]);
        }
#else
        const auto& tbl = tables();
        const uint16_t* dp_sq = tbl.delta_pow3[static_cast<size_t>(sq)].data();
        for (int p = 0; p < kNumPatterns; ++p) {
            d1_out.base[p] = static_cast<uint16_t>(e2.base[p] - dp_sq[p]);
        }
        uint64_t f = flipped;
        while (f) {
            const int fsq = __builtin_ctzll(f);
            f &= (f - 1ULL);
            ++nf;
            const uint16_t* dp2 = tbl.delta_pow3_x2[static_cast<size_t>(fsq)].data();
            for (int p = 0; p < kNumPatterns; ++p) {
                d1_out.base[p] = static_cast<uint16_t>(d1_out.base[p] - dp2[p]);
            }
        }
#endif
        if constexpr (kHasSurplus) {
            d1_out.my_discs  = static_cast<uint8_t>(e2.opp_discs - nf);
            d1_out.opp_discs = static_cast<uint8_t>(e2.my_discs + 1u + nf);
        }
        if constexpr (kHasGlobalFeats) {
            d1_out.P      = e2.O ^ flipped;
            d1_out.O      = e2.P | (1ULL << sq) | flipped;
            d1_out.parity = static_cast<uint8_t>(e2.parity ^ kEvalClockQuadBit[static_cast<size_t>(sq)]);
        }
    }

    // Ultra-fast d=1 NWS leaf evaluator:
    //   - Zero make/unmake mutation
    //   - Touches ONLY hot w[] (724 KiB) + L1 NL head (180 B)
    //   - NEVER reads cold var[] (returns sigma = 0)
    //   - Bit-exact match with evaluate() score (PV/NWS 100% consistent)
    EvalOutput evaluate_d1_child(const PreInvertedState& st, int sq, uint64_t flipped,
                                 uint64_t cP, uint64_t cO, int child_ply,
                                 int /*alpha*/, int /*beta*/, int /*fg_margin*/,
                                 bool /*use_fg*/, uint64_t /*c_moves*/ = ~0ULL) const noexcept {
        uint8_t nf = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t v[kNumNeonRegs];
        compute_d1_regs(st, sq, flipped, v, nf);
        const uint8_t child_disc_p = kHasSurplus
            ? static_cast<uint8_t>(st.opp_discs - nf)
            : 0u;
        const uint8_t child_disc_o = kHasGlobalFeats
            ? static_cast<uint8_t>(st.my_discs + 1u + nf)
            : 0u;
        const uint8_t child_pmask = kHasGlobalFeats
            ? static_cast<uint8_t>(st.parity ^ kEvalClockQuadBit[static_cast<size_t>(sq)])
            : 0u;
        const int16_t sc = eval_score_from_regs(child_ply, v, child_disc_p, child_disc_o, cP, cO, child_pmask);
        return EvalOutput{sc, 0u};
#else
        alignas(16) uint16_t eff[kNumPatterns];
        compute_d1_eff(st, sq, flipped, eff, nf);
        const uint8_t child_disc_p = kHasSurplus
            ? static_cast<uint8_t>(st.opp_discs - nf)
            : 0u;
        const uint8_t child_disc_o = kHasGlobalFeats
            ? static_cast<uint8_t>(st.my_discs + 1u + nf)
            : 0u;
        const uint8_t child_pmask = kHasGlobalFeats
            ? static_cast<uint8_t>(st.parity ^ kEvalClockQuadBit[static_cast<size_t>(sq)])
            : 0u;
        const int16_t sc = eval_score_from_eff(child_ply, eff, child_disc_p, child_disc_o, cP, cO, child_pmask);
        return EvalOutput{sc, 0u};
#endif
    }

    EvalOutput evaluate_d1_child_cached(const PreInvertedState& st, int sq, uint64_t flipped,
                                        uint64_t cP, uint64_t cO, int child_ply,
                                        D1EvalCache& cache) const noexcept {
        if constexpr (PatternVer != 3) {
            (void)cache;
            return evaluate_d1_child(st, sq, flipped, cP, cO, child_ply, -SCORE_MAX, SCORE_MAX, 0, false, ~0ULL);
        } else {
            const int st_id = stage_idx(child_ply);
            const auto& tab = weights_->stages[static_cast<size_t>(st_id)];
            if (use_nl_head_ && !weights_->has_folded_fm() && tab.qb_enabled) {
                return evaluate_d1_child(st, sq, flipped, cP, cO, child_ply, -SCORE_MAX, SCORE_MAX, 0, false, ~0ULL);
            }

            const auto& tbl = tables();
            uint8_t nf = 0u;
            alignas(16) uint16_t eff[kNumPatterns];
#if defined(__ARM_NEON) || defined(__aarch64__)
            uint16x8_t v[kNumNeonRegs];
            compute_d1_regs(st, sq, flipped, v, nf);
            for (int k = 0; k < kNumNeonRegs; ++k) {
                vst1q_u16(eff + k * 8, v[k]);
            }
#else
            compute_d1_eff(st, sq, flipped, eff, nf);
#endif

            uint64_t chg_lin = 0ULL;
            uint16_t chg_fm  = 0u;
            uint64_t chg_bb  = (1ULL << sq) | flipped;
            while (chg_bb) {
                const int fsq = __builtin_ctzll(chg_bb);
                chg_bb &= (chg_bb - 1ULL);
                chg_lin |= tbl.sq_pat64_mask[static_cast<size_t>(fsq)];
                chg_fm  |= tbl.sq_fm16_mask[static_cast<size_t>(fsq)];
            }

            const uint8_t child_disc_p = static_cast<uint8_t>(st.opp_discs - nf);
            const uint8_t child_pmask  = static_cast<uint8_t>(st.parity ^ kEvalClockQuadBit[static_cast<size_t>(sq)]);
            uint8_t pot_idx = 32u, stab_idx = 16u;
#if defined(__ARM_NEON) || defined(__aarch64__)
            compute_pot_and_estab_idx_neon(cP, cO, pot_idx, stab_idx);
#else
            compute_pot_and_estab_idx_scalar(cP, cO, pot_idx, stab_idx);
#endif

            const int8_t*  w8  = tab.w_i8;
            const int16_t* w16 = tab.w_i16;
            int32_t lin_q3 = 0;
            int32_t fm_q3  = 0;

            if (cache.state == 0u) {
                if constexpr (kEnableD1LprLinear) {
                    int32_t sum_a = 0, sum_b = 0, sum_c = 0, sum_i16 = 0;
                    for (int p = 0; p < 4; ++p) {
                        const int8_t wv = w8[kV3I8Off[0] + eff[p]];
                        cache.lin_w8[p] = wv; sum_a += wv;
                    }
                    for (int p = 4; p < 8; ++p) {
                        const int8_t wv = w8[kV3I8Off[1] + eff[p]];
                        cache.lin_w8[p] = wv; sum_a += wv;
                    }
                    for (int p = 8; p < 12; ++p) {
                        const int8_t wv = w8[kV3I8Off[2] + eff[p]];
                        cache.lin_w8[p] = wv; sum_b += wv;
                    }
                    for (int p = 12; p < 16; ++p) {
                        const int8_t wv = w8[kV3I8Off[3] + eff[p]];
                        cache.lin_w8[p] = wv; sum_a += wv;
                    }
                    for (int p = 16; p < 24; ++p) {
                        const int8_t wv = w8[kV3I8Off[4] + eff[p]];
                        cache.lin_w8[p] = wv; sum_a += wv;
                    }
                    for (int p = 24; p < 28; ++p) {
                        const int8_t wv = w8[kV3I8Off[5] + eff[p]];
                        cache.lin_w8[p] = wv; sum_b += wv;
                    }
                    for (int p = 28; p < 32; ++p) {
                        const int8_t wv = w8[kV3I8Off[6] + eff[p]];
                        cache.lin_w8[p] = wv; sum_c += wv;
                    }
                    for (int p = 32; p < 36; ++p) {
                        const int8_t wv = w8[kV3I8Off[7] + eff[p]];
                        cache.lin_w8[p] = wv; sum_c += wv;
                    }
                    for (int p = 36; p < 40; ++p) {
                        const int8_t wv = w8[kV3I8Off[8] + eff[p]];
                        cache.lin_w8[p] = wv; sum_c += wv;
                    }
                    for (int p = 40; p < 44; ++p) {
                        const int8_t wv = w8[kV3I8Off[9] + eff[p]];
                        cache.lin_w8[p] = wv; sum_c += wv;
                    }
                    for (int p = 44; p < 46; ++p) {
                        const int8_t wv = w8[kV3I8Off[10] + eff[p]];
                        cache.lin_w8[p] = wv; sum_c += wv;
                    }
                    for (int p = 46; p < 48; ++p) {
                        const int16_t wv = w16[kV3I16Off[11] + eff[p]];
                        cache.lin_w16[p - 46] = wv; sum_i16 += wv;
                    }
                    for (int p = 48; p < 52; ++p) {
                        const int16_t wv = w16[kV3I16Off[12] + eff[p]];
                        cache.lin_w16[p - 46] = wv; sum_i16 += wv;
                    }
                    for (int p = 52; p < 56; ++p) {
                        const int16_t wv = w16[kV3I16Off[13] + eff[p]];
                        cache.lin_w16[p - 46] = wv; sum_i16 += wv;
                    }
                    for (int p = 56; p < 60; ++p) {
                        const int8_t wv = w8[kV3I8Off[14] + eff[p]];
                        cache.lin_w8[p] = wv; sum_a += wv;
                    }
                    for (int p = 60; p < 64; ++p) {
                        const int8_t wv = w8[kV3I8Off[15] + eff[p]];
                        cache.lin_w8[p] = wv; sum_c += wv;
                    }
                    cache.lin_sum_a   = sum_a;
                    cache.lin_sum_b   = sum_b;
                    cache.lin_sum_c   = sum_c;
                    cache.lin_sum_i16 = sum_i16;
                    lin_q3 = tab.linear_bias + sum_i16
                           + static_cast<int32_t>(static_cast<uint32_t>(sum_a) << tab.stage_shift_a)
                           + static_cast<int32_t>(static_cast<uint32_t>(sum_b) << tab.stage_shift_b)
                           + static_cast<int32_t>(static_cast<uint32_t>(sum_c) << tab.stage_shift_c)
                           + static_cast<int32_t>(tab.surplus[child_disc_p]);
                } else {
#if defined(__ARM_NEON) || defined(__aarch64__)
                    lin_q3 = v3_linear_q3_from_regs(tab, v, child_disc_p);
#else
                    lin_q3 = v3_linear_q3_from_eff(tab, eff, child_disc_p);
#endif
                }

                uint8_t fm_mode = 0u;
                if (use_nl_head_) {
                    if (weights_->has_folded_fm8() && weights_->fm_table8[0].stage_enabled[st_id] != 0u) {
                        fm_mode = 2u;
                    } else if (weights_->has_folded_fm16() && weights_->fm_table[0].stage_enabled[st_id] != 0u) {
                        fm_mode = 1u;
                    }
                }
                if (fm_mode == 2u) {
                    fm_q3 = lpr_fm_init(weights_->fm_table8[0], st_id, eff, child_disc_p, child_pmask, pot_idx, stab_idx, cache);
                } else if (fm_mode == 1u) {
                    fm_q3 = lpr_fm_init(weights_->fm_table[0], st_id, eff, child_disc_p, child_pmask, pot_idx, stab_idx, cache);
                }

                cache.m0_lin_mask = chg_lin;
                cache.m0_fm_mask  = chg_fm;
                cache.fm_mode     = fm_mode;
                cache.state       = 1u;
            } else {
                if (cache.state == 1u) {
                    if constexpr (kEnableD1LprLinear) {
                        uint64_t ma = cache.m0_lin_mask & kV3LinMaskA;
                        while (ma) {
                            const int p = __builtin_ctzll(ma);
                            ma &= (ma - 1ULL);
                            const int8_t pw = w8[tbl.v3_pat_i8_off[static_cast<size_t>(p)] + st.base[p]];
                            cache.lin_sum_a += static_cast<int32_t>(pw) - static_cast<int32_t>(cache.lin_w8[p]);
                            cache.lin_w8[p] = pw;
                        }
                        uint64_t mb = cache.m0_lin_mask & kV3LinMaskB;
                        while (mb) {
                            const int p = __builtin_ctzll(mb);
                            mb &= (mb - 1ULL);
                            const int8_t pw = w8[tbl.v3_pat_i8_off[static_cast<size_t>(p)] + st.base[p]];
                            cache.lin_sum_b += static_cast<int32_t>(pw) - static_cast<int32_t>(cache.lin_w8[p]);
                            cache.lin_w8[p] = pw;
                        }
                        uint64_t mc = cache.m0_lin_mask & kV3LinMaskC;
                        while (mc) {
                            const int p = __builtin_ctzll(mc);
                            mc &= (mc - 1ULL);
                            const int8_t pw = w8[tbl.v3_pat_i8_off[static_cast<size_t>(p)] + st.base[p]];
                            cache.lin_sum_c += static_cast<int32_t>(pw) - static_cast<int32_t>(cache.lin_w8[p]);
                            cache.lin_w8[p] = pw;
                        }
                        uint64_t md = cache.m0_lin_mask & kV3LinMaskD;
                        while (md) {
                            const int p = __builtin_ctzll(md);
                            md &= (md - 1ULL);
                            const int16_t pw = w16[tbl.v3_pat_i16_off[static_cast<size_t>(p - 46)] + st.base[p]];
                            cache.lin_sum_i16 += static_cast<int32_t>(pw) - static_cast<int32_t>(cache.lin_w16[p - 46]);
                            cache.lin_w16[p - 46] = pw;
                        }
                    }
                    if (cache.fm_mode == 2u) {
                        lpr_fm_repair(weights_->fm_table8[0], st.base, cache);
                    } else if (cache.fm_mode == 1u) {
                        lpr_fm_repair(weights_->fm_table[0], st.base, cache);
                    }
                    cache.state = 2u;
                }

                // state == 2: pure differential read from parent snapshot
                if constexpr (kEnableD1LprLinear) {
                    int32_t sum_a   = cache.lin_sum_a;
                    int32_t sum_b   = cache.lin_sum_b;
                    int32_t sum_c   = cache.lin_sum_c;
                    int32_t sum_i16 = cache.lin_sum_i16;
                    uint64_t ma = chg_lin & kV3LinMaskA;
                    while (ma) {
                        const int p = __builtin_ctzll(ma);
                        ma &= (ma - 1ULL);
                        sum_a += static_cast<int32_t>(w8[tbl.v3_pat_i8_off[static_cast<size_t>(p)] + eff[p]])
                               - static_cast<int32_t>(cache.lin_w8[p]);
                    }
                    uint64_t mb = chg_lin & kV3LinMaskB;
                    while (mb) {
                        const int p = __builtin_ctzll(mb);
                        mb &= (mb - 1ULL);
                        sum_b += static_cast<int32_t>(w8[tbl.v3_pat_i8_off[static_cast<size_t>(p)] + eff[p]])
                               - static_cast<int32_t>(cache.lin_w8[p]);
                    }
                    uint64_t mc = chg_lin & kV3LinMaskC;
                    while (mc) {
                        const int p = __builtin_ctzll(mc);
                        mc &= (mc - 1ULL);
                        sum_c += static_cast<int32_t>(w8[tbl.v3_pat_i8_off[static_cast<size_t>(p)] + eff[p]])
                               - static_cast<int32_t>(cache.lin_w8[p]);
                    }
                    uint64_t md = chg_lin & kV3LinMaskD;
                    while (md) {
                        const int p = __builtin_ctzll(md);
                        md &= (md - 1ULL);
                        sum_i16 += static_cast<int32_t>(w16[tbl.v3_pat_i16_off[static_cast<size_t>(p - 46)] + eff[p]])
                                 - static_cast<int32_t>(cache.lin_w16[p - 46]);
                    }
                    lin_q3 = tab.linear_bias + sum_i16
                           + static_cast<int32_t>(static_cast<uint32_t>(sum_a) << tab.stage_shift_a)
                           + static_cast<int32_t>(static_cast<uint32_t>(sum_b) << tab.stage_shift_b)
                           + static_cast<int32_t>(static_cast<uint32_t>(sum_c) << tab.stage_shift_c)
                           + static_cast<int32_t>(tab.surplus[child_disc_p]);
                } else {
#if defined(__ARM_NEON) || defined(__aarch64__)
                    lin_q3 = v3_linear_q3_from_regs(tab, v, child_disc_p);
#else
                    lin_q3 = v3_linear_q3_from_eff(tab, eff, child_disc_p);
#endif
                }

                if (cache.fm_mode == 2u) {
                    fm_q3 = lpr_fm_diff(weights_->fm_table8[0], st_id, eff, chg_fm,
                                        child_disc_p, child_pmask, pot_idx, stab_idx, cache);
                } else if (cache.fm_mode == 1u) {
                    fm_q3 = lpr_fm_diff(weights_->fm_table[0], st_id, eff, chg_fm,
                                        child_disc_p, child_pmask, pot_idx, stab_idx, cache);
                }
            }

            const int32_t total_q3 = lin_q3
                                   + static_cast<int32_t>(tab.parity_lut[child_pmask])
                                   + static_cast<int32_t>(tab.potmob_diff[pot_idx])
                                   + static_cast<int32_t>(tab.edge_stab_diff[stab_idx])
                                   + fm_q3;
            const int16_t sc = static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
            return EvalOutput{sc, 0u};
        }
    }

    // Fast 1-ply move ordering delta score (linear 64-pattern + surplus sum only, zero NL/QB, zero var)
    int16_t eval_mo_delta_neon(const PreInvertedState& st, int sq, uint64_t flipped,
                               int child_ply) const noexcept {
        uint8_t nf = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t v[kNumNeonRegs];
        compute_d1_regs(st, sq, flipped, v, nf);
        const uint8_t child_disc_p = kHasSurplus
            ? static_cast<uint8_t>(st.opp_discs - nf)
            : 0u;
        return eval_linear_from_regs(child_ply, v, child_disc_p);
#else
        alignas(16) uint16_t eff[kNumPatterns];
        compute_d1_eff(st, sq, flipped, eff, nf);
        const uint8_t child_disc_p = kHasSurplus
            ? static_cast<uint8_t>(st.opp_discs - nf)
            : 0u;
        return eval_linear_from_eff(child_ply, eff, child_disc_p);
#endif
    }

    // Score-only evaluation directly from current stack frame (zero STLF, zero VarStageTable)
    int16_t evaluate_score_only(int ply) const noexcept {
        const EvalFrame& cur = stack_[sp_];
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t v[kNumNeonRegs];
        if (cur.stm == 0u) {
            for (int k = 0; k < kNumNeonRegs; ++k) {
                v[k] = vld1q_u16(cur.idx + k * 8);
            }
        } else {
            const uint16_t* mp = tables().max_idx_arr.data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                v[k] = vsubq_u16(vld1q_u16(mp + off), vld1q_u16(cur.idx + off));
            }
        }
        return eval_score_from_regs(ply, v, cur.p_cnt, cur.o_cnt, cur.cur_P, cur.cur_O, cur.parity);
#else
        alignas(16) uint16_t eff[kNumPatterns];
        compute_current_eff(eff);
        return eval_score_from_eff(ply, eff, cur.p_cnt, cur.o_cnt, cur.cur_P, cur.cur_O, cur.parity);
#endif
    }

    // Sigma-only evaluation directly from current stack frame (avoids re-running 64-pattern score)
    uint16_t evaluate_sigma_only(int ply) const noexcept {
        if (!use_sigma_) return 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const EvalFrame& cur = stack_[sp_];
        uint16x8_t v[kNumNeonRegs];
        if (cur.stm == 0u) {
            for (int k = 0; k < kNumNeonRegs; ++k) {
                v[k] = vld1q_u16(cur.idx + k * 8);
            }
        } else {
            const uint16_t* mp = tables().max_idx_arr.data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                v[k] = vsubq_u16(vld1q_u16(mp + off), vld1q_u16(cur.idx + off));
            }
        }
        return compute_sigma_from_regs(ply, v);
#else
        alignas(16) uint16_t eff[kNumPatterns];
        compute_current_eff(eff);
        const uint8_t* vp  = weights_->var_ptr(stage_idx(ply));
        const auto&    tbl = tables();
        uint32_t var_sum = 0u;
        for (int i = 0; i < kVarInsts; ++i) {
            const uint8_t p = tbl.var_pat_idx[static_cast<size_t>(i)];
            var_sum += static_cast<uint32_t>(vp[tbl.var_off[static_cast<size_t>(i)] + eff[p]]);
        }
        if (var_sum == 0u) return 0u;
        const uint32_t lut_i = std::clamp<uint32_t>((var_sum + 4u) >> 3, 1u, 255u);
        return p2core_sqrt_lut()[lut_i];
#endif
    }

    // Score-only evaluation directly from a prepared d=2 state (zero re-inversion, zero STLF)
    int16_t eval_score_from_d2_state(int ply, const PreInvertedState& d2_st) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t v[kNumNeonRegs];
        for (int k = 0; k < kNumNeonRegs; ++k) {
            v[k] = vld1q_u16(d2_st.base + k * 8);
        }
        return eval_score_from_regs(ply, v, d2_st.my_discs, d2_st.opp_discs, d2_st.P, d2_st.O, d2_st.parity);
#else
        return eval_score_from_eff(ply, d2_st.base, d2_st.my_discs, d2_st.opp_discs, d2_st.P, d2_st.O, d2_st.parity);
#endif
    }

    EvalOutput evaluate_with_moves(uint64_t /*P*/, uint64_t /*O*/, int ply,
                                   uint64_t /*mP_known*/) const noexcept {
        if (!use_sigma_) {
            return EvalOutput{evaluate_score_only(ply), 0u};
        }
        const EvalFrame& cur = stack_[sp_];
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t v[kNumNeonRegs];
        if (cur.stm == 0u) {
            for (int k = 0; k < kNumNeonRegs; ++k) {
                v[k] = vld1q_u16(cur.idx + k * 8);
            }
        } else {
            const uint16_t* mp = tables().max_idx_arr.data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                v[k] = vsubq_u16(vld1q_u16(mp + off), vld1q_u16(cur.idx + off));
            }
        }
        return eval_full_with_sigma_from_regs(ply, v, cur.p_cnt, cur.o_cnt, cur.cur_P, cur.cur_O, cur.parity);
#else
        alignas(16) uint16_t eff[kNumPatterns];
        compute_current_eff(eff);
        return eval_full_with_sigma(ply, eff, cur.p_cnt, cur.o_cnt, cur.cur_P, cur.cur_O, cur.parity);
#endif
    }

    EvalOutput evaluate(uint64_t P, uint64_t O, int ply) const noexcept {
        return evaluate_with_moves(P, O, ply, ~0ULL);
    }

    EvalOutput evaluate_stateless(uint64_t P, uint64_t O, int ply) const noexcept {
        alignas(16) uint16_t eff[kNumPatterns];
        extract_indices(P, O, eff);
        const uint8_t p_cnt = kHasSurplus ? static_cast<uint8_t>(bb::popcount(P)) : 0u;
        const uint8_t o_cnt = kHasGlobalFeats ? static_cast<uint8_t>(bb::popcount(O)) : 0u;
        const uint8_t pmask = kHasGlobalFeats ? quad_parity_mask(P, O) : 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t v[kNumNeonRegs];
        for (int k = 0; k < kNumNeonRegs; ++k) {
            v[k] = vld1q_u16(eff + k * 8);
        }
        if (!use_sigma_) {
            return EvalOutput{eval_score_from_regs(ply, v, p_cnt, o_cnt, P, O, pmask), 0u};
        }
        return eval_full_with_sigma_from_regs(ply, v, p_cnt, o_cnt, P, O, pmask);
#else
        if (!use_sigma_) {
            return EvalOutput{eval_score_from_eff(ply, eff, p_cnt, o_cnt, P, O, pmask), 0u};
        }
        return eval_full_with_sigma(ply, eff, p_cnt, o_cnt, P, O, pmask);
#endif
    }

    // Pure-scalar (zero-NEON) reference evaluation for bit-exactness verification.
    EvalOutput evaluate_scalar_ref(uint64_t P, uint64_t O, int ply) const noexcept {
        uint8_t trit[64]{};
        for (int sq = 0; sq < 64; ++sq) {
            if ((P >> sq) & 1ULL)      trit[sq] = 0u;
            else if ((O >> sq) & 1ULL) trit[sq] = 2u;
            else                       trit[sq] = 1u;
        }
        const auto& tbl = tables();
        uint16_t eff[kNumPatterns]{};
        for (int p = 0; p < kNumPatterns; ++p) {
            const auto& pd = tbl.pats[static_cast<size_t>(p)];
            uint32_t idx = 0u;
            uint32_t pw  = 1u;
            for (int c = 0; c < static_cast<int>(pd.num_cells); ++c) {
                idx += static_cast<uint32_t>(trit[pd.cells[c]]) * pw;
                pw *= 3u;
            }
            eff[p] = static_cast<uint16_t>(idx);
        }

        const uint8_t disc_p = kHasSurplus ? static_cast<uint8_t>(bb::popcount(P)) : 0u;
        const uint8_t disc_o = kHasGlobalFeats ? static_cast<uint8_t>(bb::popcount(O)) : 0u;
        const uint8_t pmask  = kHasGlobalFeats ? quad_parity_mask(P, O) : 0u;
        const auto&   tab    = weights_->stages[static_cast<size_t>(stage_idx(ply))];

        int16_t sc = 0;
        if constexpr (PatternVer == 3) {
            int32_t total_q3 = v3_linear_q3_from_eff(tab, eff, disc_p);
            uint8_t pot_idx = 32u, stab_idx = 16u;
            compute_pot_and_estab_idx_scalar(P, O, pot_idx, stab_idx);
            total_q3 += static_cast<int32_t>(tab.parity_lut[pmask])
                      + static_cast<int32_t>(tab.potmob_diff[pot_idx])
                      + static_cast<int32_t>(tab.edge_stab_diff[stab_idx]);
            if (use_nl_head_) {
                if (weights_->has_folded_fm8()) {
                    total_q3 += eval_folded_fm_q3_from_eff(
                        weights_->fm_table8[0], stage_idx(ply), eff, disc_p, pmask, pot_idx, stab_idx);
                } else if (weights_->has_folded_fm16()) {
                    total_q3 += eval_folded_fm_q3_from_eff(
                        weights_->fm_table[0], stage_idx(ply), eff, disc_p, pmask, pot_idx, stab_idx);
                } else if (tab.qb_enabled) {
                    total_q3 += eval_quad_bilinear_q3(tab, eff, pmask, disc_p, disc_o);
                }
            }
            sc = static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        } else {
            const int16_t*  wp = tab.w;
            const uint32_t* wo = tbl.w_off.data();
            int32_t g[kNumGroups]{};
            int32_t total_q3 = tab.linear_bias;
            if constexpr (kHasSurplus) {
                total_q3 += static_cast<int32_t>(tab.surplus[disc_p]);
            }
            for (int grp = 0; grp < kNumGroups; ++grp) {
                const int base = grp * kGroupSize;
                int32_t gs = 0;
                for (int k = 0; k < kGroupSize; ++k) {
                    gs += static_cast<int32_t>(wp[wo[base + k] + eff[base + k]]);
                }
                g[grp] = gs;
                total_q3 += gs;
            }
            if (use_nl_head_ && tab.nl_enabled) {
                int16_t x[kNumGroups]{};
                for (int k = 0; k < kNumGroups; ++k) {
                    x[k] = static_cast<int16_t>(std::clamp<int32_t>(asr32<7>(g[k] + 64), -255, 255));
                }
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
                total_q3 += asr32<4>(nl_q3 + 8);
            }
            sc = static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        }

        uint16_t sig = 0u;
        if (use_sigma_) {
            const uint8_t* vp = weights_->var_ptr(stage_idx(ply));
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

    EvalOutput evaluate_stateless_fast(uint64_t P, uint64_t O, int ply) const noexcept {
        alignas(16) uint16_t eff[kNumPatterns];
        extract_indices(P, O, eff);
        const uint8_t p_cnt = kHasSurplus ? static_cast<uint8_t>(bb::popcount(P)) : 0u;
        return EvalOutput{eval_linear_from_eff(ply, eff, p_cnt), 0u};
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
    static void apply_move_delta_copy(const uint16_t* src, uint16_t* dst,
                                      int sq, uint64_t flipped, bool add_dir,
                                      uint8_t& out_nf) noexcept {
        const auto& tbl = tables();
        uint8_t nf = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const uint16_t* dp_sq = tbl.delta_pow3[static_cast<size_t>(sq)].data();
        const uint64_t f_rest = flipped & (flipped - 1ULL);
        if (add_dir) {
            if (f_rest == 0ULL) {
                if (flipped != 0ULL) {
                    out_nf = 1u;
                    const int f0 = __builtin_ctzll(flipped);
                    const uint16_t* dp2_0 = tbl.delta_pow3_x2[static_cast<size_t>(f0)].data();
                    for (int k = 0; k < kNumNeonRegs; ++k) {
                        const int off = k * 8;
                        vst1q_u16(dst + off,
                                  vaddq_u16(vaddq_u16(vld1q_u16(src + off), vld1q_u16(dp_sq + off)),
                                            vld1q_u16(dp2_0 + off)));
                    }
                } else {
                    out_nf = 0u;
                    for (int k = 0; k < kNumNeonRegs; ++k) {
                        const int off = k * 8;
                        vst1q_u16(dst + off,
                                  vaddq_u16(vld1q_u16(src + off), vld1q_u16(dp_sq + off)));
                    }
                }
                return;
            }
            if ((f_rest & (f_rest - 1ULL)) == 0ULL) {
                out_nf = 2u;
                const int f0 = __builtin_ctzll(flipped);
                const int f1 = 63 - __builtin_clzll(flipped);
                const uint16_t* dp2_0 = tbl.delta_pow3_x2[static_cast<size_t>(f0)].data();
                const uint16_t* dp2_1 = tbl.delta_pow3_x2[static_cast<size_t>(f1)].data();
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    const int off = k * 8;
                    const uint16x8_t sum_f = vaddq_u16(vld1q_u16(dp2_0 + off), vld1q_u16(dp2_1 + off));
                    vst1q_u16(dst + off,
                              vaddq_u16(vaddq_u16(vld1q_u16(src + off), vld1q_u16(dp_sq + off)), sum_f));
                }
                return;
            }
            uint16x8_t v[kNumNeonRegs];
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                v[k] = vaddq_u16(vld1q_u16(src + off), vld1q_u16(dp_sq + off));
            }
            uint64_t f = flipped;
            while (f) {
                const int fsq = __builtin_ctzll(f);
                f &= (f - 1ULL);
                ++nf;
                const uint16_t* dp2 = tbl.delta_pow3_x2[static_cast<size_t>(fsq)].data();
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    v[k] = vaddq_u16(v[k], vld1q_u16(dp2 + k * 8));
                }
            }
            for (int k = 0; k < kNumNeonRegs; ++k) vst1q_u16(dst + k * 8, v[k]);
        } else {
            if (f_rest == 0ULL) {
                if (flipped != 0ULL) {
                    out_nf = 1u;
                    const int f0 = __builtin_ctzll(flipped);
                    const uint16_t* dp2_0 = tbl.delta_pow3_x2[static_cast<size_t>(f0)].data();
                    for (int k = 0; k < kNumNeonRegs; ++k) {
                        const int off = k * 8;
                        vst1q_u16(dst + off,
                                  vsubq_u16(vsubq_u16(vld1q_u16(src + off), vld1q_u16(dp_sq + off)),
                                            vld1q_u16(dp2_0 + off)));
                    }
                } else {
                    out_nf = 0u;
                    for (int k = 0; k < kNumNeonRegs; ++k) {
                        const int off = k * 8;
                        vst1q_u16(dst + off,
                                  vsubq_u16(vld1q_u16(src + off), vld1q_u16(dp_sq + off)));
                    }
                }
                return;
            }
            if ((f_rest & (f_rest - 1ULL)) == 0ULL) {
                out_nf = 2u;
                const int f0 = __builtin_ctzll(flipped);
                const int f1 = 63 - __builtin_clzll(flipped);
                const uint16_t* dp2_0 = tbl.delta_pow3_x2[static_cast<size_t>(f0)].data();
                const uint16_t* dp2_1 = tbl.delta_pow3_x2[static_cast<size_t>(f1)].data();
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    const int off = k * 8;
                    const uint16x8_t sum_f = vaddq_u16(vld1q_u16(dp2_0 + off), vld1q_u16(dp2_1 + off));
                    vst1q_u16(dst + off,
                              vsubq_u16(vsubq_u16(vld1q_u16(src + off), vld1q_u16(dp_sq + off)), sum_f));
                }
                return;
            }
            uint16x8_t v[kNumNeonRegs];
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                v[k] = vsubq_u16(vld1q_u16(src + off), vld1q_u16(dp_sq + off));
            }
            uint64_t f = flipped;
            while (f) {
                const int fsq = __builtin_ctzll(f);
                f &= (f - 1ULL);
                ++nf;
                const uint16_t* dp2 = tbl.delta_pow3_x2[static_cast<size_t>(fsq)].data();
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    v[k] = vsubq_u16(v[k], vld1q_u16(dp2 + k * 8));
                }
            }
            for (int k = 0; k < kNumNeonRegs; ++k) vst1q_u16(dst + k * 8, v[k]);
        }
#else
        std::memcpy(dst, src, kNumPatterns * sizeof(uint16_t));
        const uint8_t cnt = tbl.sq_count[static_cast<size_t>(sq)];
        const auto& lst   = tbl.sq_updates[static_cast<size_t>(sq)];
        if (add_dir) {
            for (uint8_t i = 0; i < cnt; ++i) {
                dst[lst[i].pat] = static_cast<uint16_t>(dst[lst[i].pat] + lst[i].pow3);
            }
            uint64_t f = flipped;
            while (f) {
                const int fsq = __builtin_ctzll(f);
                f &= (f - 1ULL);
                ++nf;
                const uint8_t fcnt = tbl.sq_count[static_cast<size_t>(fsq)];
                const auto& flst   = tbl.sq_updates[static_cast<size_t>(fsq)];
                for (uint8_t i = 0; i < fcnt; ++i) {
                    dst[flst[i].pat] = static_cast<uint16_t>(dst[flst[i].pat] + (flst[i].pow3 << 1));
                }
            }
        } else {
            for (uint8_t i = 0; i < cnt; ++i) {
                dst[lst[i].pat] = static_cast<uint16_t>(dst[lst[i].pat] - lst[i].pow3);
            }
            uint64_t f = flipped;
            while (f) {
                const int fsq = __builtin_ctzll(f);
                f &= (f - 1ULL);
                ++nf;
                const uint8_t fcnt = tbl.sq_count[static_cast<size_t>(fsq)];
                const auto& flst   = tbl.sq_updates[static_cast<size_t>(fsq)];
                for (uint8_t i = 0; i < fcnt; ++i) {
                    dst[flst[i].pat] = static_cast<uint16_t>(dst[flst[i].pat] - (flst[i].pow3 << 1));
                }
            }
        }
#endif
        out_nf = nf;
    }

    inline void compute_current_eff(uint16_t eff[kNumPatterns]) const noexcept {
        const EvalFrame& cur = stack_[sp_];
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (cur.stm == 0u) {
            for (int k = 0; k < kNumNeonRegs; ++k) {
                vst1q_u16(eff + k * 8, vld1q_u16(cur.idx + k * 8));
            }
        } else {
            const uint16_t* mp = tables().max_idx_arr.data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                vst1q_u16(eff + off, vsubq_u16(vld1q_u16(mp + off), vld1q_u16(cur.idx + off)));
            }
        }
#else
        if (cur.stm == 0u) {
            std::memcpy(eff, cur.idx, sizeof(cur.idx));
        } else {
            const auto& mp = tables().max_idx_arr;
            for (int p = 0; p < kNumPatterns; ++p) {
                eff[p] = static_cast<uint16_t>(mp[p] - cur.idx[p]);
            }
        }
#endif
    }

#if defined(__ARM_NEON) || defined(__aarch64__)
    inline void compute_d1_regs(const PreInvertedState& st, int sq, uint64_t flipped,
                                uint16x8_t v[kNumNeonRegs], uint8_t& out_nf) const noexcept {
        const auto& tbl = tables();
        const uint16_t* dp_sq = tbl.delta_pow3[static_cast<size_t>(sq)].data();
        const uint64_t f_rest = flipped & (flipped - 1ULL);
        if (f_rest == 0ULL) {
            if (flipped != 0ULL) {
                out_nf = 1u;
                const int f0 = __builtin_ctzll(flipped);
                const uint16_t* dp2_0 = tbl.delta_pow3_x2[static_cast<size_t>(f0)].data();
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    const int off = k * 8;
                    v[k] = vaddq_u16(vaddq_u16(vld1q_u16(st.base + off), vld1q_u16(dp_sq + off)),
                                     vld1q_u16(dp2_0 + off));
                }
            } else {
                out_nf = 0u;
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    const int off = k * 8;
                    v[k] = vaddq_u16(vld1q_u16(st.base + off), vld1q_u16(dp_sq + off));
                }
            }
        } else if ((f_rest & (f_rest - 1ULL)) == 0ULL) {
            out_nf = 2u;
            const int f0 = __builtin_ctzll(flipped);
            const int f1 = 63 - __builtin_clzll(flipped);
            const uint16_t* dp2_0 = tbl.delta_pow3_x2[static_cast<size_t>(f0)].data();
            const uint16_t* dp2_1 = tbl.delta_pow3_x2[static_cast<size_t>(f1)].data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                const uint16x8_t sum_f = vaddq_u16(vld1q_u16(dp2_0 + off), vld1q_u16(dp2_1 + off));
                v[k] = vaddq_u16(vaddq_u16(vld1q_u16(st.base + off), vld1q_u16(dp_sq + off)), sum_f);
            }
        } else {
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                v[k] = vaddq_u16(vld1q_u16(st.base + off), vld1q_u16(dp_sq + off));
            }
            uint8_t nf = 0u;
            uint64_t f = flipped;
            while (f) {
                const int fsq = __builtin_ctzll(f);
                f &= (f - 1ULL);
                ++nf;
                const uint16_t* dp2 = tbl.delta_pow3_x2[static_cast<size_t>(fsq)].data();
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    v[k] = vaddq_u16(v[k], vld1q_u16(dp2 + k * 8));
                }
            }
            out_nf = nf;
        }
    }

    inline void compute_d2_to_d1_regs(const PreInvertedState& e2, int sq, uint64_t flipped,
                                      uint16x8_t v[kNumNeonRegs], uint8_t& out_nf) const noexcept {
        const auto& tbl = tables();
        const uint16_t* dp_sq = tbl.delta_pow3[static_cast<size_t>(sq)].data();
        const uint64_t f_rest = flipped & (flipped - 1ULL);
        if (f_rest == 0ULL) {
            if (flipped != 0ULL) {
                out_nf = 1u;
                const int f0 = __builtin_ctzll(flipped);
                const uint16_t* dp2_0 = tbl.delta_pow3_x2[static_cast<size_t>(f0)].data();
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    const int off = k * 8;
                    v[k] = vsubq_u16(vsubq_u16(vld1q_u16(e2.base + off), vld1q_u16(dp_sq + off)),
                                     vld1q_u16(dp2_0 + off));
                }
            } else {
                out_nf = 0u;
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    const int off = k * 8;
                    v[k] = vsubq_u16(vld1q_u16(e2.base + off), vld1q_u16(dp_sq + off));
                }
            }
        } else if ((f_rest & (f_rest - 1ULL)) == 0ULL) {
            out_nf = 2u;
            const int f0 = __builtin_ctzll(flipped);
            const int f1 = 63 - __builtin_clzll(flipped);
            const uint16_t* dp2_0 = tbl.delta_pow3_x2[static_cast<size_t>(f0)].data();
            const uint16_t* dp2_1 = tbl.delta_pow3_x2[static_cast<size_t>(f1)].data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                const uint16x8_t sum_f = vaddq_u16(vld1q_u16(dp2_0 + off), vld1q_u16(dp2_1 + off));
                v[k] = vsubq_u16(vsubq_u16(vld1q_u16(e2.base + off), vld1q_u16(dp_sq + off)), sum_f);
            }
        } else {
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                v[k] = vsubq_u16(vld1q_u16(e2.base + off), vld1q_u16(dp_sq + off));
            }
            uint8_t nf = 0u;
            uint64_t f = flipped;
            while (f) {
                const int fsq = __builtin_ctzll(f);
                f &= (f - 1ULL);
                ++nf;
                const uint16_t* dp2 = tbl.delta_pow3_x2[static_cast<size_t>(fsq)].data();
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    v[k] = vsubq_u16(v[k], vld1q_u16(dp2 + k * 8));
                }
            }
            out_nf = nf;
        }
    }

    static inline int32_t sum4_same_type(const int16_t* base, uint64_t q) noexcept {
        return static_cast<int32_t>(base[static_cast<uint16_t>(q)])
             + static_cast<int32_t>(base[static_cast<uint16_t>(q >> 16)])
             + static_cast<int32_t>(base[static_cast<uint16_t>(q >> 32)])
             + static_cast<int32_t>(base[static_cast<uint16_t>(q >> 48)]);
    }

    static inline int32_t sum4_same_type_i8(const int8_t* base, uint64_t q) noexcept {
        return static_cast<int32_t>(base[static_cast<uint16_t>(q)])
             + static_cast<int32_t>(base[static_cast<uint16_t>(q >> 16)])
             + static_cast<int32_t>(base[static_cast<uint16_t>(q >> 32)])
             + static_cast<int32_t>(base[static_cast<uint16_t>(q >> 48)]);
    }

    static inline uint32_t sum4_same_type_u8(const uint8_t* base, uint64_t q) noexcept {
        return static_cast<uint32_t>(base[static_cast<uint16_t>(q)])
             + static_cast<uint32_t>(base[static_cast<uint16_t>(q >> 16)])
             + static_cast<uint32_t>(base[static_cast<uint16_t>(q >> 32)])
             + static_cast<uint32_t>(base[static_cast<uint16_t>(q >> 48)]);
    }

    static inline int32_t sum4_split22(const int16_t* b0, const int16_t* b1, uint64_t q) noexcept {
        return static_cast<int32_t>(b0[static_cast<uint16_t>(q)])
             + static_cast<int32_t>(b0[static_cast<uint16_t>(q >> 16)])
             + static_cast<int32_t>(b1[static_cast<uint16_t>(q >> 32)])
             + static_cast<int32_t>(b1[static_cast<uint16_t>(q >> 48)]);
    }

    template <typename TabT>
    static inline int32_t eval_nl_head_neon(const TabT& tab, int32x4_t vg0, int32x4_t vg1) noexcept {
        const int32x4_t vmin = vdupq_n_s32(-255);
        const int32x4_t vmax = vdupq_n_s32(255);
        const int32x4_t x0 = vminq_s32(vmaxq_s32(vrshrq_n_s32(vg0, 7), vmin), vmax);
        const int32x4_t x1 = vminq_s32(vmaxq_s32(vrshrq_n_s32(vg1, 7), vmin), vmax);
        const int16x8_t vx = vcombine_s16(vqmovn_s32(x0), vqmovn_s32(x1));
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
    }

    static inline int32_t v3_linear_q3_from_regs(const StageTableV3& tab,
                                                 const uint16x8_t v[kNumNeonRegs],
                                                 uint8_t disc_p) noexcept {
        const int8_t*  w8  = tab.w_i8;
        const int16_t* w16 = tab.w_i16;
        const uint64x2_t q0 = vreinterpretq_u64_u16(v[0]);
        const uint64x2_t q1 = vreinterpretq_u64_u16(v[1]);
        const uint64x2_t q2 = vreinterpretq_u64_u16(v[2]);
        const uint64x2_t q3 = vreinterpretq_u64_u16(v[3]);
        const uint64x2_t q4 = vreinterpretq_u64_u16(v[4]);
        const uint64x2_t q5 = vreinterpretq_u64_u16(v[5]);
        const uint64x2_t q6 = vreinterpretq_u64_u16(v[6]);
        const uint64x2_t q7 = vreinterpretq_u64_u16(v[7]);

        // Group A types: 0, 1, 3, 4 (8 insts), 14 -> shift << tab.stage_shift_a to Q3
        const int32_t s8_0  = sum4_same_type_i8(w8 + kV3I8Off[0],  vgetq_lane_u64(q0, 0))
                            + sum4_same_type_i8(w8 + kV3I8Off[1],  vgetq_lane_u64(q0, 1));
        const int32_t s8_1  = sum4_same_type_i8(w8 + kV3I8Off[3],  vgetq_lane_u64(q1, 1))
                            + sum4_same_type_i8(w8 + kV3I8Off[14], vgetq_lane_u64(q7, 0));
        const int32_t s8_2  = sum4_same_type_i8(w8 + kV3I8Off[4],  vgetq_lane_u64(q2, 0))
                            + sum4_same_type_i8(w8 + kV3I8Off[4],  vgetq_lane_u64(q2, 1));
        const int32_t sum_i8_a = s8_0 + s8_1 + s8_2;

        // Group B types: 2, 5 -> shift << tab.stage_shift_b to Q3
        // Group C types: 6, 7, 8, 9, 10 (2 insts), 15 -> shift << tab.stage_shift_c to Q3
        const uint64_t q5_hi = vgetq_lane_u64(q5, 1);
        const int32_t s16_0 = sum4_same_type_i8(w8 + kV3I8Off[2],  vgetq_lane_u64(q1, 0))
                            + sum4_same_type_i8(w8 + kV3I8Off[5],  vgetq_lane_u64(q3, 0));
        const int32_t s16_1 = sum4_same_type_i8(w8 + kV3I8Off[6],  vgetq_lane_u64(q3, 1))
                            + sum4_same_type_i8(w8 + kV3I8Off[7],  vgetq_lane_u64(q4, 0));
        const int32_t s16_2 = sum4_same_type_i8(w8 + kV3I8Off[8],  vgetq_lane_u64(q4, 1))
                            + sum4_same_type_i8(w8 + kV3I8Off[9],  vgetq_lane_u64(q5, 0));
        const int32_t s16_3 = sum4_same_type_i8(w8 + kV3I8Off[15], vgetq_lane_u64(q7, 1))
                            + static_cast<int32_t>(w8[kV3I8Off[10] + static_cast<uint16_t>(q5_hi)])
                            + static_cast<int32_t>(w8[kV3I8Off[10] + static_cast<uint16_t>(q5_hi >> 16)]);
        const int32_t sum_i8_b = s16_0;
        const int32_t sum_i8_c = s16_1 + s16_2 + s16_3;

        // Scale 1024/disc (int16) types: 11 (2 insts), 12 (4 insts), 13 (4 insts)
        const int32_t sum_i16 =
              static_cast<int32_t>(w16[kV3I16Off[11] + static_cast<uint16_t>(q5_hi >> 32)])
            + static_cast<int32_t>(w16[kV3I16Off[11] + static_cast<uint16_t>(q5_hi >> 48)])
            + sum4_same_type(w16 + kV3I16Off[12], vgetq_lane_u64(q6, 0))
            + sum4_same_type(w16 + kV3I16Off[13], vgetq_lane_u64(q6, 1));

        return tab.linear_bias + sum_i16
             + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_a) << tab.stage_shift_a)
             + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_b) << tab.stage_shift_b)
             + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_c) << tab.stage_shift_c)
             + static_cast<int32_t>(tab.surplus[disc_p]);
    }

    static inline int32_t v3_linear_and_qb_q3_from_regs(const StageTableV3& tab,
                                                         const uint16x8_t v[kNumNeonRegs],
                                                         uint8_t pmask,
                                                         uint8_t disc_p,
                                                         uint8_t disc_o) noexcept {
        const int8_t*  w8  = tab.w_i8;
        const int16_t* w16 = tab.w_i16;
        const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
        const uint64_t q0_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 1);
        const uint64_t q1_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[1]), 0);
        const uint64_t q1_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[1]), 1);
        const uint64_t q2_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[2]), 0);
        const uint64_t q2_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[2]), 1);
        const uint64_t q3_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[3]), 0);
        const uint64_t q3_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[3]), 1);
        const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
        const uint64_t q4_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 1);
        const uint64_t q5_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[5]), 0);
        const uint64_t q5_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[5]), 1);
        const uint64_t q6_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[6]), 0);
        const uint64_t q6_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[6]), 1);
        const uint64_t q7_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[7]), 0);
        const uint64_t q7_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[7]), 1);

        const int32_t e_side_i8[4] = {
            static_cast<int32_t>(w8[kV3I8Off[0] + static_cast<uint16_t>(q0_lo)])
          + static_cast<int32_t>(w8[kV3I8Off[1] + static_cast<uint16_t>(q0_hi)])
          + static_cast<int32_t>(w8[kV3I8Off[14] + static_cast<uint16_t>(q7_lo)]),
            static_cast<int32_t>(w8[kV3I8Off[0] + static_cast<uint16_t>(q0_lo >> 16)])
          + static_cast<int32_t>(w8[kV3I8Off[1] + static_cast<uint16_t>(q0_hi >> 16)])
          + static_cast<int32_t>(w8[kV3I8Off[14] + static_cast<uint16_t>(q7_lo >> 16)]),
            static_cast<int32_t>(w8[kV3I8Off[0] + static_cast<uint16_t>(q0_lo >> 32)])
          + static_cast<int32_t>(w8[kV3I8Off[1] + static_cast<uint16_t>(q0_hi >> 32)])
          + static_cast<int32_t>(w8[kV3I8Off[14] + static_cast<uint16_t>(q7_lo >> 32)]),
            static_cast<int32_t>(w8[kV3I8Off[0] + static_cast<uint16_t>(q0_lo >> 48)])
          + static_cast<int32_t>(w8[kV3I8Off[1] + static_cast<uint16_t>(q0_hi >> 48)])
          + static_cast<int32_t>(w8[kV3I8Off[14] + static_cast<uint16_t>(q7_lo >> 48)])
        };

        const int32_t t3[4] = {
            static_cast<int32_t>(w8[kV3I8Off[3] + static_cast<uint16_t>(q1_hi)]),
            static_cast<int32_t>(w8[kV3I8Off[3] + static_cast<uint16_t>(q1_hi >> 16)]),
            static_cast<int32_t>(w8[kV3I8Off[3] + static_cast<uint16_t>(q1_hi >> 32)]),
            static_cast<int32_t>(w8[kV3I8Off[3] + static_cast<uint16_t>(q1_hi >> 48)])
        };
        const int32_t t4a[4] = {
            static_cast<int32_t>(w8[kV3I8Off[4] + static_cast<uint16_t>(q2_lo)]),
            static_cast<int32_t>(w8[kV3I8Off[4] + static_cast<uint16_t>(q2_lo >> 16)]),
            static_cast<int32_t>(w8[kV3I8Off[4] + static_cast<uint16_t>(q2_lo >> 32)]),
            static_cast<int32_t>(w8[kV3I8Off[4] + static_cast<uint16_t>(q2_lo >> 48)])
        };
        const int32_t t4b[4] = {
            static_cast<int32_t>(w8[kV3I8Off[4] + static_cast<uint16_t>(q2_hi)]),
            static_cast<int32_t>(w8[kV3I8Off[4] + static_cast<uint16_t>(q2_hi >> 16)]),
            static_cast<int32_t>(w8[kV3I8Off[4] + static_cast<uint16_t>(q2_hi >> 32)]),
            static_cast<int32_t>(w8[kV3I8Off[4] + static_cast<uint16_t>(q2_hi >> 48)])
        };
        const int32_t c8_i8[4] = {
            t3[0] + t4a[0] + t4b[3],
            t3[1] + t4a[1] + t4b[0],
            t3[2] + t4a[2] + t4b[1],
            t3[3] + t4a[3] + t4b[2]
        };
        const int32_t sum_i8_a =
            (e_side_i8[0] + e_side_i8[1] + e_side_i8[2] + e_side_i8[3]) +
            (c8_i8[0] + c8_i8[1] + c8_i8[2] + c8_i8[3]);

        const int32_t c16_i8[4] = {
            static_cast<int32_t>(w8[kV3I8Off[2] + static_cast<uint16_t>(q1_lo)])
          + static_cast<int32_t>(w8[kV3I8Off[5] + static_cast<uint16_t>(q3_lo)]),
            static_cast<int32_t>(w8[kV3I8Off[2] + static_cast<uint16_t>(q1_lo >> 16)])
          + static_cast<int32_t>(w8[kV3I8Off[5] + static_cast<uint16_t>(q3_lo >> 16)]),
            static_cast<int32_t>(w8[kV3I8Off[2] + static_cast<uint16_t>(q1_lo >> 32)])
          + static_cast<int32_t>(w8[kV3I8Off[5] + static_cast<uint16_t>(q3_lo >> 32)]),
            static_cast<int32_t>(w8[kV3I8Off[2] + static_cast<uint16_t>(q1_lo >> 48)])
          + static_cast<int32_t>(w8[kV3I8Off[5] + static_cast<uint16_t>(q3_lo >> 48)])
        };
        const int32_t sum_i8_b = c16_i8[0] + c16_i8[1] + c16_i8[2] + c16_i8[3];

        const int32_t in_i8[4] = {
            static_cast<int32_t>(w8[kV3I8Off[6] + static_cast<uint16_t>(q3_hi)]),
            static_cast<int32_t>(w8[kV3I8Off[6] + static_cast<uint16_t>(q3_hi >> 16)]),
            static_cast<int32_t>(w8[kV3I8Off[6] + static_cast<uint16_t>(q3_hi >> 32)]),
            static_cast<int32_t>(w8[kV3I8Off[6] + static_cast<uint16_t>(q3_hi >> 48)])
        };
        const int32_t sum_i8_c =
            (in_i8[0] + in_i8[1] + in_i8[2] + in_i8[3])
          + sum4_same_type_i8(w8 + kV3I8Off[7],  q4_lo)
          + sum4_same_type_i8(w8 + kV3I8Off[8],  q4_hi)
          + sum4_same_type_i8(w8 + kV3I8Off[9],  q5_lo)
          + sum4_same_type_i8(w8 + kV3I8Off[15], q7_hi)
          + static_cast<int32_t>(w8[kV3I8Off[10] + static_cast<uint16_t>(q5_hi)])
          + static_cast<int32_t>(w8[kV3I8Off[10] + static_cast<uint16_t>(q5_hi >> 16)]);

        const int32_t t12_0 = static_cast<int32_t>(w16[kV3I16Off[12] + static_cast<uint16_t>(q6_lo)]);
        const int32_t t12_1 = static_cast<int32_t>(w16[kV3I16Off[12] + static_cast<uint16_t>(q6_lo >> 16)]);
        const int32_t t12_2 = static_cast<int32_t>(w16[kV3I16Off[12] + static_cast<uint16_t>(q6_lo >> 32)]);
        const int32_t t12_3 = static_cast<int32_t>(w16[kV3I16Off[12] + static_cast<uint16_t>(q6_lo >> 48)]);
        const int32_t d7_main_i16 = t12_0 + t12_2;
        const int32_t d7_anti_i16 = t12_1 + t12_3;
        const int32_t sum_i16 =
              static_cast<int32_t>(w16[kV3I16Off[11] + static_cast<uint16_t>(q5_hi >> 32)])
            + static_cast<int32_t>(w16[kV3I16Off[11] + static_cast<uint16_t>(q5_hi >> 48)])
            + (d7_main_i16 + d7_anti_i16)
            + sum4_same_type(w16 + kV3I16Off[13], q6_hi);

        const int32_t lin_q3 = tab.linear_bias + sum_i16
            + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_a) << tab.stage_shift_a)
            + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_b) << tab.stage_shift_b)
            + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_c) << tab.stage_shift_c)
            + static_cast<int32_t>(tab.surplus[disc_p]);

        // Exact dyadic double QuadBilinear residual (identical arithmetic to eval_quad_bilinear_q3)
        const double sA = static_cast<double>(1u << tab.stage_shift_a) / 1024.0;
        const double sB = static_cast<double>(1u << tab.stage_shift_b) / 1024.0;
        const double sC = static_cast<double>(1u << tab.stage_shift_c) / 1024.0;

        const double e_side[4] = {
            static_cast<double>(e_side_i8[0]) * sA,
            static_cast<double>(e_side_i8[1]) * sA,
            static_cast<double>(e_side_i8[2]) * sA,
            static_cast<double>(e_side_i8[3]) * sA
        };
        const double d7_main = static_cast<double>(d7_main_i16) * (0.5 / 1024.0);
        const double d7_anti = static_cast<double>(d7_anti_i16) * (0.5 / 1024.0);

        double vc[4], ve[4], vi[4], vp[4];
        for (int q = 0; q < 4; ++q) {
            const int q_prev = (q + 3) & 3;
            vc[q] = std::clamp(static_cast<double>(c8_i8[q]) * sA + static_cast<double>(c16_i8[q]) * sB, -16.0, 16.0);
            ve[q] = std::clamp(0.5 * (e_side[q] + e_side[q_prev]), -16.0, 16.0);
            const double in_val = static_cast<double>(in_i8[q]) * sC + ((q & 1) ? d7_anti : d7_main);
            vi[q] = std::clamp(in_val, -16.0, 16.0);
            vp[q] = ((pmask >> q) & 1u) ? 1.0 : -1.0;
        }
        const double m_ctx = static_cast<double>(static_cast<int>(disc_p) - static_cast<int>(disc_o)) * 0.0625;
        double f[kQuadBilinearDim];
        f[0] = 0.25 * (vc[0] * ve[0] + vc[1] * ve[1] + vc[2] * ve[2] + vc[3] * ve[3]);
        f[1] = 0.25 * (vc[0] * vi[0] + vc[1] * vi[1] + vc[2] * vi[2] + vc[3] * vi[3]);
        f[2] = 0.25 * (ve[0] * vi[0] + ve[1] * vi[1] + ve[2] * vi[2] + ve[3] * vi[3]);
        f[3] = 0.25 * (vc[0] * vp[0] + vc[1] * vp[1] + vc[2] * vp[2] + vc[3] * vp[3]);
        f[4] = 0.25 * (ve[0] * vp[0] + ve[1] * vp[1] + ve[2] * vp[2] + ve[3] * vp[3]);
        f[5] = 0.25 * (vc[0] * vc[1] + vc[1] * vc[2] + vc[2] * vc[3] + vc[3] * vc[0]);
        f[6] = 0.50 * (vc[0] * vc[2] + vc[1] * vc[3]);
        f[7] = 0.25 * (vc[0] + vc[1] + vc[2] + vc[3]) * m_ctx;

        double res = 0.0;
        for (int i = 0; i < kQuadBilinearDim; ++i) {
            res += static_cast<double>(tab.qb_w[i]) * f[i];
        }
        res = std::clamp(res, -12.0, 12.0);
        return lin_q3 + static_cast<int32_t>(std::lround(res * 1024.0));
    }

    static inline int32_t eval_folded_fm_q3_from_regs(const FoldedFmTable& fm,
                                                       int st,
                                                       const uint16x8_t v[kNumNeonRegs],
                                                       uint8_t disc_p,
                                                       uint8_t pmask,
                                                       uint8_t pot_idx,
                                                       uint8_t stab_idx) noexcept {
        if (fm.stage_enabled[st] == 0u) return 0;
        const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
        const uint64_t q1_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[1]), 1);
        const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
        const uint64_t q5_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[5]), 1);

        const int8_t* p0  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo))];
        const int8_t* p1  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 16))];
        const int8_t* p2  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 32))];
        const int8_t* p3  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 48))];
        const int8_t* p4  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q1_hi))];
        const int8_t* p5  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q1_hi >> 16))];
        const int8_t* p6  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q1_hi >> 32))];
        const int8_t* p7  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q1_hi >> 48))];
        const int8_t* p8  = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q4_lo))];
        const int8_t* p9  = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q4_lo >> 16))];
        const int8_t* p10 = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q4_lo >> 32))];
        const int8_t* p11 = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q4_lo >> 48))];
        const int8_t* p12 = fm.v_pat[3][fast_mod_6561(static_cast<uint16_t>(q5_hi))];
        const int8_t* p13 = fm.v_pat[3][fast_mod_6561(static_cast<uint16_t>(q5_hi >> 16))];
        const int8_t* p14 = fm.v_pat[4][static_cast<uint16_t>(q5_hi >> 32)];
        const int8_t* p15 = fm.v_pat[4][static_cast<uint16_t>(q5_hi >> 48)];

        __builtin_prefetch(p8,  0, 1);
        __builtin_prefetch(p9,  0, 1);
        __builtin_prefetch(p10, 0, 1);
        __builtin_prefetch(p11, 0, 1);
        __builtin_prefetch(p12, 0, 1);
        __builtin_prefetch(p13, 0, 1);
        __builtin_prefetch(p14, 0, 1);
        __builtin_prefetch(p15, 0, 1);

        int16x8_t a_lo = vdupq_n_s16(0), a_hi = vdupq_n_s16(0);
        int16x8_t b_lo = vdupq_n_s16(0), b_hi = vdupq_n_s16(0);
        auto add_pair = [&](const int8_t* px, const int8_t* py, int16x8_t& lo, int16x8_t& hi) noexcept {
            const int8x16_t vx = vld1q_s8(px);
            const int8x16_t vy = vld1q_s8(py);
            lo = vaddq_s16(lo, vaddl_s8(vget_low_s8(vx), vget_low_s8(vy)));
            hi = vaddq_s16(hi, vaddl_high_s8(vx, vy));
        };
        add_pair(p0,  p1,  a_lo, a_hi);
        add_pair(p2,  p3,  b_lo, b_hi);
        add_pair(p4,  p5,  a_lo, a_hi);
        add_pair(p6,  p7,  b_lo, b_hi);
        add_pair(p8,  p9,  a_lo, a_hi);
        add_pair(p10, p11, b_lo, b_hi);
        add_pair(p12, p13, a_lo, a_hi);
        add_pair(p14, p15, b_lo, b_hi);
        add_pair(fm.v_surplus[disc_p], fm.v_parity[pmask],   a_lo, a_hi);
        add_pair(fm.v_potmob[pot_idx], fm.v_estab[stab_idx], b_lo, b_hi);

        int16x8_t s_lo = vaddq_s16(vaddq_s16(a_lo, b_lo), vld1q_s16(fm.fm_bias[st]));
        int16x8_t s_hi = vaddq_s16(vaddq_s16(a_hi, b_hi), vld1q_s16(fm.fm_bias[st] + 8));

        const int16x8_t vmin = vdupq_n_s16(-1024);
        const int16x8_t vmax = vdupq_n_s16(1024);
        s_lo = vminq_s16(vmaxq_s16(s_lo, vmin), vmax);
        s_hi = vminq_s16(vmaxq_s16(s_hi, vmin), vmax);

        const int16x8_t sq_lo = vcombine_s16(
            vqrshrn_n_s32(vmull_s16(vget_low_s16(s_lo), vget_low_s16(s_lo)), 5),
            vqrshrn_n_s32(vmull_high_s16(s_lo, s_lo), 5));
        const int16x8_t sq_hi = vcombine_s16(
            vqrshrn_n_s32(vmull_s16(vget_low_s16(s_hi), vget_low_s16(s_hi)), 5),
            vqrshrn_n_s32(vmull_high_s16(s_hi, s_hi), 5));

        const int16x8_t a_lo_w = vld1q_s16(fm.alpha[st]);
        const int16x8_t a_hi_w = vld1q_s16(fm.alpha[st] + 8);
        int32x4_t acc = vmlal_s16(vmull_s16(vget_low_s16(a_lo_w), vget_low_s16(sq_lo)),
                                  vget_low_s16(a_hi_w), vget_low_s16(sq_hi));
        acc = vmlal_high_s16(acc, a_lo_w, sq_lo);
        acc = vmlal_high_s16(acc, a_hi_w, sq_hi);
        const int32_t dot = vaddvq_s32(acc);
        return asr32<8>(dot + 128);
    }

    static inline int32_t eval_folded_fm_q3_from_regs(const FoldedFmTable8& fm,
                                                       int st,
                                                       const uint16x8_t v[kNumNeonRegs],
                                                       uint8_t disc_p,
                                                       uint8_t pmask,
                                                       uint8_t pot_idx,
                                                       uint8_t stab_idx) noexcept {
        if (fm.stage_enabled[st] == 0u) return 0;
        const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
        const uint64_t q1_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[1]), 1);
        const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
        const uint64_t q5_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[5]), 1);

        const int8_t* p0  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo))];
        const int8_t* p1  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 16))];
        const int8_t* p2  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 32))];
        const int8_t* p3  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 48))];
        const int8_t* p4  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q1_hi))];
        const int8_t* p5  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q1_hi >> 16))];
        const int8_t* p6  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q1_hi >> 32))];
        const int8_t* p7  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q1_hi >> 48))];
        const int8_t* p8  = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q4_lo))];
        const int8_t* p9  = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q4_lo >> 16))];
        const int8_t* p10 = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q4_lo >> 32))];
        const int8_t* p11 = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q4_lo >> 48))];
        const int8_t* p12 = fm.v_pat[3][fast_mod_6561(static_cast<uint16_t>(q5_hi))];
        const int8_t* p13 = fm.v_pat[3][fast_mod_6561(static_cast<uint16_t>(q5_hi >> 16))];
        const int8_t* p14 = fm.v_pat[4][static_cast<uint16_t>(q5_hi >> 32)];
        const int8_t* p15 = fm.v_pat[4][static_cast<uint16_t>(q5_hi >> 48)];

        __builtin_prefetch(p8,  0, 1);
        __builtin_prefetch(p9,  0, 1);
        __builtin_prefetch(p10, 0, 1);
        __builtin_prefetch(p11, 0, 1);
        __builtin_prefetch(p12, 0, 1);
        __builtin_prefetch(p13, 0, 1);
        __builtin_prefetch(p14, 0, 1);
        __builtin_prefetch(p15, 0, 1);

        auto pair8 = [](const int8_t* px, const int8_t* py) noexcept -> int16x8_t {
            return vaddl_s8(vld1_s8(px), vld1_s8(py));
        };
        int16x8_t s0 = pair8(p0, p1);
        int16x8_t s1 = pair8(p2, p3);
        int16x8_t s2 = pair8(p4, p5);
        int16x8_t s3 = pair8(p6, p7);
        s0 = vaddq_s16(s0, pair8(p8,  p9));
        s1 = vaddq_s16(s1, pair8(p10, p11));
        s2 = vaddq_s16(s2, pair8(p12, p13));
        s3 = vaddq_s16(s3, pair8(p14, p15));
        s0 = vaddq_s16(s0, pair8(fm.v_surplus[disc_p], fm.v_parity[pmask]));
        s1 = vaddq_s16(s1, pair8(fm.v_potmob[pot_idx], fm.v_estab[stab_idx]));

        int16x8_t s = vaddq_s16(vaddq_s16(vaddq_s16(s0, s1), vaddq_s16(s2, s3)),
                                vld1q_s16(fm.fm_bias[st]));
        s = vminq_s16(vmaxq_s16(s, vdupq_n_s16(-1024)), vdupq_n_s16(1024));
        const int16x8_t sq = vcombine_s16(
            vqrshrn_n_s32(vmull_s16(vget_low_s16(s), vget_low_s16(s)), 5),
            vqrshrn_n_s32(vmull_high_s16(s, s), 5));
        const int16x8_t a = vld1q_s16(fm.alpha[st]);
        int32x4_t acc = vmull_s16(vget_low_s16(a), vget_low_s16(sq));
        acc = vmlal_high_s16(acc, a, sq);
        return asr32<8>(vaddvq_s32(acc) + 128);
    }

    template <int Rank>
    static inline int32_t lpr_fm_finalize_neon(const FoldedFmTableT<Rank>& fm, int st,
                                               int16x8_t pat_lo, int16x8_t pat_hi,
                                               uint8_t disc_p, uint8_t pmask,
                                               uint8_t pot_idx, uint8_t stab_idx) noexcept {
        if constexpr (Rank == 8) {
            const int16x8_t g0 = vaddl_s8(vld1_s8(fm.v_surplus[disc_p]), vld1_s8(fm.v_parity[pmask]));
            const int16x8_t g1 = vaddl_s8(vld1_s8(fm.v_potmob[pot_idx]), vld1_s8(fm.v_estab[stab_idx]));
            int16x8_t s = vaddq_s16(vaddq_s16(pat_lo, vaddq_s16(g0, g1)), vld1q_s16(fm.fm_bias[st]));
            s = vminq_s16(vmaxq_s16(s, vdupq_n_s16(-1024)), vdupq_n_s16(1024));
            const int16x8_t sq = vcombine_s16(
                vqrshrn_n_s32(vmull_s16(vget_low_s16(s), vget_low_s16(s)), 5),
                vqrshrn_n_s32(vmull_high_s16(s, s), 5));
            const int16x8_t a = vld1q_s16(fm.alpha[st]);
            int32x4_t acc = vmull_s16(vget_low_s16(a), vget_low_s16(sq));
            acc = vmlal_high_s16(acc, a, sq);
            return asr32<8>(vaddvq_s32(acc) + 128);
        } else {
            const int8x16_t gs0 = vld1q_s8(fm.v_surplus[disc_p]);
            const int8x16_t gp0 = vld1q_s8(fm.v_parity[pmask]);
            const int8x16_t gm0 = vld1q_s8(fm.v_potmob[pot_idx]);
            const int8x16_t ge0 = vld1q_s8(fm.v_estab[stab_idx]);
            const int16x8_t g_lo = vaddq_s16(vaddl_s8(vget_low_s8(gs0), vget_low_s8(gp0)),
                                             vaddl_s8(vget_low_s8(gm0), vget_low_s8(ge0)));
            const int16x8_t g_hi = vaddq_s16(vaddl_high_s8(gs0, gp0),
                                             vaddl_high_s8(gm0, ge0));
            int16x8_t s_lo = vaddq_s16(vaddq_s16(pat_lo, g_lo), vld1q_s16(fm.fm_bias[st]));
            int16x8_t s_hi = vaddq_s16(vaddq_s16(pat_hi, g_hi), vld1q_s16(fm.fm_bias[st] + 8));
            const int16x8_t vmin = vdupq_n_s16(-1024);
            const int16x8_t vmax = vdupq_n_s16(1024);
            s_lo = vminq_s16(vmaxq_s16(s_lo, vmin), vmax);
            s_hi = vminq_s16(vmaxq_s16(s_hi, vmin), vmax);
            const int16x8_t sq_lo = vcombine_s16(
                vqrshrn_n_s32(vmull_s16(vget_low_s16(s_lo), vget_low_s16(s_lo)), 5),
                vqrshrn_n_s32(vmull_high_s16(s_lo, s_lo), 5));
            const int16x8_t sq_hi = vcombine_s16(
                vqrshrn_n_s32(vmull_s16(vget_low_s16(s_hi), vget_low_s16(s_hi)), 5),
                vqrshrn_n_s32(vmull_high_s16(s_hi, s_hi), 5));
            const int16x8_t a_lo_w = vld1q_s16(fm.alpha[st]);
            const int16x8_t a_hi_w = vld1q_s16(fm.alpha[st] + 8);
            int32x4_t acc = vmlal_s16(vmull_s16(vget_low_s16(a_lo_w), vget_low_s16(sq_lo)),
                                      vget_low_s16(a_hi_w), vget_low_s16(sq_hi));
            acc = vmlal_high_s16(acc, a_lo_w, sq_lo);
            acc = vmlal_high_s16(acc, a_hi_w, sq_hi);
            return asr32<8>(vaddvq_s32(acc) + 128);
        }
    }

    template <int Rank>
    static inline int32_t lpr_fm_init(const FoldedFmTableT<Rank>& fm, int st,
                                      const uint16_t eff[kNumPatterns],
                                      uint8_t disc_p, uint8_t pmask,
                                      uint8_t pot_idx, uint8_t stab_idx,
                                      D1EvalCache& cache) noexcept {
        const int8_t* ptrs[kFmNumPatInsts] = {
            fm.v_pat[0][fast_mod_6561(eff[0])],
            fm.v_pat[0][fast_mod_6561(eff[1])],
            fm.v_pat[0][fast_mod_6561(eff[2])],
            fm.v_pat[0][fast_mod_6561(eff[3])],
            fm.v_pat[1][fast_mod_6561(eff[12])],
            fm.v_pat[1][fast_mod_6561(eff[13])],
            fm.v_pat[1][fast_mod_6561(eff[14])],
            fm.v_pat[1][fast_mod_6561(eff[15])],
            fm.v_pat[2][fast_mod_6561(eff[32])],
            fm.v_pat[2][fast_mod_6561(eff[33])],
            fm.v_pat[2][fast_mod_6561(eff[34])],
            fm.v_pat[2][fast_mod_6561(eff[35])],
            fm.v_pat[3][fast_mod_6561(eff[44])],
            fm.v_pat[3][fast_mod_6561(eff[45])],
            fm.v_pat[4][eff[46]],
            fm.v_pat[4][eff[47]]
        };
        for (int k = 8; k < kFmNumPatInsts; ++k) __builtin_prefetch(ptrs[k], 0, 1);

        if constexpr (Rank == 8) {
            int16x8_t s0 = vdupq_n_s16(0), s1 = vdupq_n_s16(0);
            for (int k = 0; k < kFmNumPatInsts; k += 2) {
                const int8x8_t v0 = vld1_s8(ptrs[k]);
                const int8x8_t v1 = vld1_s8(ptrs[k + 1]);
                vst1_s8(cache.fm_v[k],     v0);
                vst1_s8(cache.fm_v[k + 1], v1);
                const int16x8_t p = vaddl_s8(v0, v1);
                if (k & 2) s1 = vaddq_s16(s1, p);
                else       s0 = vaddq_s16(s0, p);
            }
            const int16x8_t pat_s = vaddq_s16(s0, s1);
            vst1q_s16(cache.fm_s, pat_s);
            return lpr_fm_finalize_neon(fm, st, pat_s, vdupq_n_s16(0), disc_p, pmask, pot_idx, stab_idx);
        } else {
            int16x8_t a_lo = vdupq_n_s16(0), a_hi = vdupq_n_s16(0);
            int16x8_t b_lo = vdupq_n_s16(0), b_hi = vdupq_n_s16(0);
            for (int k = 0; k < kFmNumPatInsts; k += 2) {
                const int8x16_t vx = vld1q_s8(ptrs[k]);
                const int8x16_t vy = vld1q_s8(ptrs[k + 1]);
                vst1q_s8(cache.fm_v[k],     vx);
                vst1q_s8(cache.fm_v[k + 1], vy);
                const int16x8_t p_lo = vaddl_s8(vget_low_s8(vx), vget_low_s8(vy));
                const int16x8_t p_hi = vaddl_high_s8(vx, vy);
                if (k & 2) {
                    b_lo = vaddq_s16(b_lo, p_lo);
                    b_hi = vaddq_s16(b_hi, p_hi);
                } else {
                    a_lo = vaddq_s16(a_lo, p_lo);
                    a_hi = vaddq_s16(a_hi, p_hi);
                }
            }
            const int16x8_t pat_lo = vaddq_s16(a_lo, b_lo);
            const int16x8_t pat_hi = vaddq_s16(a_hi, b_hi);
            vst1q_s16(cache.fm_s,     pat_lo);
            vst1q_s16(cache.fm_s + 8, pat_hi);
            return lpr_fm_finalize_neon(fm, st, pat_lo, pat_hi, disc_p, pmask, pot_idx, stab_idx);
        }
    }

    template <int Rank>
    static inline void lpr_fm_repair(const FoldedFmTableT<Rank>& fm,
                                     const uint16_t base_idx[kNumPatterns],
                                     D1EvalCache& cache) noexcept {
        uint16_t mf = cache.m0_fm_mask;
        if (!mf) return;
        if constexpr (Rank == 8) {
            int16x8_t s = vld1q_s16(cache.fm_s);
            while (mf) {
                const int k = __builtin_ctz(static_cast<unsigned>(mf));
                mf &= static_cast<uint16_t>(mf - 1u);
                const uint16_t idx = base_idx[kFmPatIdx[static_cast<size_t>(k)]];
                const uint32_t fidx = (k < 14) ? fast_mod_6561(idx) : static_cast<uint32_t>(idx);
                const int8x8_t vp = vld1_s8(fm.v_pat[kFmFtOfInst[static_cast<size_t>(k)]][fidx]);
                const int8x8_t vc = vld1_s8(cache.fm_v[k]);
                s = vaddq_s16(s, vsubl_s8(vp, vc));
                vst1_s8(cache.fm_v[k], vp);
            }
            vst1q_s16(cache.fm_s, s);
        } else {
            int16x8_t s_lo = vld1q_s16(cache.fm_s);
            int16x8_t s_hi = vld1q_s16(cache.fm_s + 8);
            while (mf) {
                const int k = __builtin_ctz(static_cast<unsigned>(mf));
                mf &= static_cast<uint16_t>(mf - 1u);
                const uint16_t idx = base_idx[kFmPatIdx[static_cast<size_t>(k)]];
                const uint32_t fidx = (k < 14) ? fast_mod_6561(idx) : static_cast<uint32_t>(idx);
                const int8x16_t vp = vld1q_s8(fm.v_pat[kFmFtOfInst[static_cast<size_t>(k)]][fidx]);
                const int8x16_t vc = vld1q_s8(cache.fm_v[k]);
                s_lo = vaddq_s16(s_lo, vsubl_s8(vget_low_s8(vp), vget_low_s8(vc)));
                s_hi = vaddq_s16(s_hi, vsubl_high_s8(vp, vc));
                vst1q_s8(cache.fm_v[k], vp);
            }
            vst1q_s16(cache.fm_s,     s_lo);
            vst1q_s16(cache.fm_s + 8, s_hi);
        }
    }

    template <int Rank>
    static inline int32_t lpr_fm_diff(const FoldedFmTableT<Rank>& fm, int st,
                                      const uint16_t eff[kNumPatterns], uint16_t chg_fm,
                                      uint8_t disc_p, uint8_t pmask,
                                      uint8_t pot_idx, uint8_t stab_idx,
                                      const D1EvalCache& cache) noexcept {
        uint16_t mf = chg_fm;
        if constexpr (Rank == 8) {
            int16x8_t s = vld1q_s16(cache.fm_s);
            while (mf) {
                const int k = __builtin_ctz(static_cast<unsigned>(mf));
                mf &= static_cast<uint16_t>(mf - 1u);
                const uint16_t idx = eff[kFmPatIdx[static_cast<size_t>(k)]];
                const uint32_t fidx = (k < 14) ? fast_mod_6561(idx) : static_cast<uint32_t>(idx);
                const int8x8_t vn = vld1_s8(fm.v_pat[kFmFtOfInst[static_cast<size_t>(k)]][fidx]);
                const int8x8_t vc = vld1_s8(cache.fm_v[k]);
                s = vaddq_s16(s, vsubl_s8(vn, vc));
            }
            return lpr_fm_finalize_neon(fm, st, s, vdupq_n_s16(0), disc_p, pmask, pot_idx, stab_idx);
        } else {
            int16x8_t s_lo = vld1q_s16(cache.fm_s);
            int16x8_t s_hi = vld1q_s16(cache.fm_s + 8);
            while (mf) {
                const int k = __builtin_ctz(static_cast<unsigned>(mf));
                mf &= static_cast<uint16_t>(mf - 1u);
                const uint16_t idx = eff[kFmPatIdx[static_cast<size_t>(k)]];
                const uint32_t fidx = (k < 14) ? fast_mod_6561(idx) : static_cast<uint32_t>(idx);
                const int8x16_t vn = vld1q_s8(fm.v_pat[kFmFtOfInst[static_cast<size_t>(k)]][fidx]);
                const int8x16_t vc = vld1q_s8(cache.fm_v[k]);
                s_lo = vaddq_s16(s_lo, vsubl_s8(vget_low_s8(vn), vget_low_s8(vc)));
                s_hi = vaddq_s16(s_hi, vsubl_high_s8(vn, vc));
            }
            return lpr_fm_finalize_neon(fm, st, s_lo, s_hi, disc_p, pmask, pot_idx, stab_idx);
        }
    }

    inline int16_t eval_linear_from_regs(int ply, const uint16x8_t v[kNumNeonRegs], uint8_t disc_p) const noexcept {
        const auto& tab = weights_->stages[static_cast<size_t>(stage_idx(ply))];
        if constexpr (PatternVer == 3) {
            const int32_t total_q3 = v3_linear_q3_from_regs(tab, v, disc_p);
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        } else {
            const int16_t* wp = tab.w;
            const uint64x2_t q0 = vreinterpretq_u64_u16(v[0]);
            const uint64x2_t q1 = vreinterpretq_u64_u16(v[1]);
            const uint64x2_t q2 = vreinterpretq_u64_u16(v[2]);
            const uint64x2_t q3 = vreinterpretq_u64_u16(v[3]);
            const uint64x2_t q4 = vreinterpretq_u64_u16(v[4]);
            const uint64x2_t q5 = vreinterpretq_u64_u16(v[5]);
            const uint64x2_t q6 = vreinterpretq_u64_u16(v[6]);
            const uint64x2_t q7 = vreinterpretq_u64_u16(v[7]);

            const int32_t g0    = sum4_same_type(wp + kTypeOff[0],  vgetq_lane_u64(q0, 0)) + sum4_same_type(wp + kTypeOff[1],  vgetq_lane_u64(q0, 1));
            const int32_t g7_hi = sum4_same_type(wp + kTypeOff[15], vgetq_lane_u64(q7, 1));
            const int32_t g1    = sum4_same_type(wp + kTypeOff[2],  vgetq_lane_u64(q1, 0)) + sum4_same_type(wp + kTypeOff[3],  vgetq_lane_u64(q1, 1));
            const int32_t g2    = sum4_same_type(wp + kTypeOff[4],  vgetq_lane_u64(q2, 0)) + sum4_same_type(wp + kTypeOff[4],  vgetq_lane_u64(q2, 1));
            const int32_t g3    = sum4_same_type(wp + kTypeOff[5],  vgetq_lane_u64(q3, 0)) + sum4_same_type(wp + kTypeOff[6],  vgetq_lane_u64(q3, 1));
            const int32_t g4    = sum4_same_type(wp + kTypeOff[7],  vgetq_lane_u64(q4, 0)) + sum4_same_type(wp + kTypeOff[8],  vgetq_lane_u64(q4, 1));
            const int32_t g5    = sum4_same_type(wp + kTypeOff[9],  vgetq_lane_u64(q5, 0)) + sum4_split22(wp + kTypeOff[10], wp + kTypeOff[11], vgetq_lane_u64(q5, 1));
            const int32_t g6    = sum4_same_type(wp + kTypeOff[12], vgetq_lane_u64(q6, 0)) + sum4_same_type(wp + kTypeOff[13], vgetq_lane_u64(q6, 1));
            const int32_t g7_lo = sum4_same_type(wp + kTypeOff[14], vgetq_lane_u64(q7, 0));
            const int32_t g7    = g7_lo + g7_hi;

            int32_t total_q3 = tab.linear_bias + ((g0 + g1) + (g2 + g3)) + ((g4 + g5) + (g6 + g7));
            if constexpr (kHasSurplus) {
                total_q3 += static_cast<int32_t>(tab.surplus[disc_p]);
            } else {
                (void)disc_p;
            }
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        }
    }

    inline int16_t eval_score_from_regs(int ply, const uint16x8_t v[kNumNeonRegs],
                                        uint8_t disc_p, uint8_t disc_o,
                                        uint64_t P, uint64_t O,
                                        uint8_t pmask) const noexcept {
        const int st_id = stage_idx(ply);
        const auto& tab = weights_->stages[static_cast<size_t>(st_id)];
        if constexpr (PatternVer == 3) {
            const bool use_fm8  = use_nl_head_ && weights_->has_folded_fm8();
            const bool use_fm16 = use_nl_head_ && !use_fm8 && weights_->has_folded_fm16();
            const bool use_fm   = use_fm8 || use_fm16;
            int32_t total_q3 = (use_nl_head_ && !use_fm && tab.qb_enabled)
                ? v3_linear_and_qb_q3_from_regs(tab, v, pmask, disc_p, disc_o)
                : v3_linear_q3_from_regs(tab, v, disc_p);
            if (use_fm) {
                const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
                if (use_fm8) {
                    const auto& fm8 = weights_->fm_table8[0];
                    __builtin_prefetch(fm8.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo))], 0, 1);
                    __builtin_prefetch(fm8.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 16))], 0, 1);
                    __builtin_prefetch(fm8.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 32))], 0, 1);
                    __builtin_prefetch(fm8.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 48))], 0, 1);
                } else {
                    const auto& fm16 = weights_->fm_table[0];
                    __builtin_prefetch(fm16.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo))], 0, 1);
                    __builtin_prefetch(fm16.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 16))], 0, 1);
                    __builtin_prefetch(fm16.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 32))], 0, 1);
                    __builtin_prefetch(fm16.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 48))], 0, 1);
                }
            }
            uint8_t pot_idx = 32u, stab_idx = 16u;
            compute_pot_and_estab_idx_neon(P, O, pot_idx, stab_idx);
            total_q3 += static_cast<int32_t>(tab.parity_lut[pmask])
                      + static_cast<int32_t>(tab.potmob_diff[pot_idx])
                      + static_cast<int32_t>(tab.edge_stab_diff[stab_idx]);
            if (use_fm8) {
                total_q3 += eval_folded_fm_q3_from_regs(
                    weights_->fm_table8[0], st_id, v, disc_p, pmask, pot_idx, stab_idx);
            } else if (use_fm16) {
                total_q3 += eval_folded_fm_q3_from_regs(
                    weights_->fm_table[0], st_id, v, disc_p, pmask, pot_idx, stab_idx);
            }
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        } else {
            (void)disc_o; (void)P; (void)O; (void)pmask;
            const int16_t* wp = tab.w;
            const uint64x2_t q0 = vreinterpretq_u64_u16(v[0]);
            const uint64x2_t q1 = vreinterpretq_u64_u16(v[1]);
            const uint64x2_t q2 = vreinterpretq_u64_u16(v[2]);
            const uint64x2_t q3 = vreinterpretq_u64_u16(v[3]);
            const uint64x2_t q4 = vreinterpretq_u64_u16(v[4]);
            const uint64x2_t q5 = vreinterpretq_u64_u16(v[5]);
            const uint64x2_t q6 = vreinterpretq_u64_u16(v[6]);
            const uint64x2_t q7 = vreinterpretq_u64_u16(v[7]);

            const int32_t g0    = sum4_same_type(wp + kTypeOff[0],  vgetq_lane_u64(q0, 0)) + sum4_same_type(wp + kTypeOff[1],  vgetq_lane_u64(q0, 1));
            const int32_t g7_hi = sum4_same_type(wp + kTypeOff[15], vgetq_lane_u64(q7, 1));
            const int32_t g1    = sum4_same_type(wp + kTypeOff[2],  vgetq_lane_u64(q1, 0)) + sum4_same_type(wp + kTypeOff[3],  vgetq_lane_u64(q1, 1));
            const int32_t g2    = sum4_same_type(wp + kTypeOff[4],  vgetq_lane_u64(q2, 0)) + sum4_same_type(wp + kTypeOff[4],  vgetq_lane_u64(q2, 1));
            const int32_t g3    = sum4_same_type(wp + kTypeOff[5],  vgetq_lane_u64(q3, 0)) + sum4_same_type(wp + kTypeOff[6],  vgetq_lane_u64(q3, 1));
            const int32_t g4    = sum4_same_type(wp + kTypeOff[7],  vgetq_lane_u64(q4, 0)) + sum4_same_type(wp + kTypeOff[8],  vgetq_lane_u64(q4, 1));
            const int32_t g5    = sum4_same_type(wp + kTypeOff[9],  vgetq_lane_u64(q5, 0)) + sum4_split22(wp + kTypeOff[10], wp + kTypeOff[11], vgetq_lane_u64(q5, 1));
            const int32_t g6    = sum4_same_type(wp + kTypeOff[12], vgetq_lane_u64(q6, 0)) + sum4_same_type(wp + kTypeOff[13], vgetq_lane_u64(q6, 1));
            const int32_t g7_lo = sum4_same_type(wp + kTypeOff[14], vgetq_lane_u64(q7, 0));
            const int32_t g7    = g7_lo + g7_hi;

            int32_t total_q3 = tab.linear_bias + ((g0 + g1) + (g2 + g3)) + ((g4 + g5) + (g6 + g7));
            if constexpr (kHasSurplus) {
                total_q3 += static_cast<int32_t>(tab.surplus[disc_p]);
            } else {
                (void)disc_p;
            }
            if (use_nl_head_ && tab.nl_enabled) {
                const int32x4_t vg0 = {g0, g1, g2, g3};
                const int32x4_t vg1 = {g4, g5, g6, g7};
                total_q3 += eval_nl_head_neon(tab, vg0, vg1);
            }
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        }
    }
#else
    template <int Rank>
    static inline int32_t lpr_fm_finalize_scalar(const FoldedFmTableT<Rank>& fm, int st,
                                                 const int16_t pat_s[kFmRank],
                                                 uint8_t disc_p, uint8_t pmask,
                                                 uint8_t pot_idx, uint8_t stab_idx) noexcept {
        int32_t dot = 0;
        for (int f = 0; f < Rank; ++f) {
            const int32_t sum = static_cast<int32_t>(pat_s[f])
                              + static_cast<int32_t>(fm.v_surplus[disc_p][f])
                              + static_cast<int32_t>(fm.v_parity[pmask][f])
                              + static_cast<int32_t>(fm.v_potmob[pot_idx][f])
                              + static_cast<int32_t>(fm.v_estab[stab_idx][f])
                              + static_cast<int32_t>(fm.fm_bias[st][f]);
            const int32_t sc   = std::clamp<int32_t>(sum, -1024, 1024);
            const int16_t sq_q = static_cast<int16_t>(std::min<int32_t>((sc * sc + 16) >> 5, 32767));
            dot += static_cast<int32_t>(fm.alpha[st][f]) * static_cast<int32_t>(sq_q);
        }
        return asr32<8>(dot + 128);
    }

    template <int Rank>
    static inline int32_t lpr_fm_init(const FoldedFmTableT<Rank>& fm, int st,
                                      const uint16_t eff[kNumPatterns],
                                      uint8_t disc_p, uint8_t pmask,
                                      uint8_t pot_idx, uint8_t stab_idx,
                                      D1EvalCache& cache) noexcept {
        for (int f = 0; f < Rank; ++f) cache.fm_s[f] = 0;
        for (int k = 0; k < kFmNumPatInsts; ++k) {
            const uint16_t idx = eff[kFmPatIdx[static_cast<size_t>(k)]];
            const uint32_t fidx = (k < 14) ? fast_mod_6561(idx) : static_cast<uint32_t>(idx);
            const int8_t* ptr = fm.v_pat[kFmFtOfInst[static_cast<size_t>(k)]][fidx];
            for (int f = 0; f < Rank; ++f) {
                cache.fm_v[k][f] = ptr[f];
                cache.fm_s[f] = static_cast<int16_t>(cache.fm_s[f] + ptr[f]);
            }
        }
        return lpr_fm_finalize_scalar(fm, st, cache.fm_s, disc_p, pmask, pot_idx, stab_idx);
    }

    template <int Rank>
    static inline void lpr_fm_repair(const FoldedFmTableT<Rank>& fm,
                                     const uint16_t base_idx[kNumPatterns],
                                     D1EvalCache& cache) noexcept {
        uint16_t mf = cache.m0_fm_mask;
        while (mf) {
            const int k = __builtin_ctz(static_cast<unsigned>(mf));
            mf &= static_cast<uint16_t>(mf - 1u);
            const uint16_t idx = base_idx[kFmPatIdx[static_cast<size_t>(k)]];
            const uint32_t fidx = (k < 14) ? fast_mod_6561(idx) : static_cast<uint32_t>(idx);
            const int8_t* vp = fm.v_pat[kFmFtOfInst[static_cast<size_t>(k)]][fidx];
            for (int f = 0; f < Rank; ++f) {
                cache.fm_s[f] = static_cast<int16_t>(cache.fm_s[f] + (static_cast<int16_t>(vp[f]) - static_cast<int16_t>(cache.fm_v[k][f])));
                cache.fm_v[k][f] = vp[f];
            }
        }
    }

    template <int Rank>
    static inline int32_t lpr_fm_diff(const FoldedFmTableT<Rank>& fm, int st,
                                      const uint16_t eff[kNumPatterns], uint16_t chg_fm,
                                      uint8_t disc_p, uint8_t pmask,
                                      uint8_t pot_idx, uint8_t stab_idx,
                                      const D1EvalCache& cache) noexcept {
        int16_t s[kFmRank];
        for (int f = 0; f < Rank; ++f) s[f] = cache.fm_s[f];
        uint16_t mf = chg_fm;
        while (mf) {
            const int k = __builtin_ctz(static_cast<unsigned>(mf));
            mf &= static_cast<uint16_t>(mf - 1u);
            const uint16_t idx = eff[kFmPatIdx[static_cast<size_t>(k)]];
            const uint32_t fidx = (k < 14) ? fast_mod_6561(idx) : static_cast<uint32_t>(idx);
            const int8_t* vn = fm.v_pat[kFmFtOfInst[static_cast<size_t>(k)]][fidx];
            for (int f = 0; f < Rank; ++f) {
                s[f] = static_cast<int16_t>(s[f] + (static_cast<int16_t>(vn[f]) - static_cast<int16_t>(cache.fm_v[k][f])));
            }
        }
        return lpr_fm_finalize_scalar(fm, st, s, disc_p, pmask, pot_idx, stab_idx);
    }
#endif

    inline void compute_d1_eff(const PreInvertedState& st, int sq, uint64_t flipped,
                               uint16_t eff[kNumPatterns], uint8_t& out_nf) const noexcept {
        const auto& tbl = tables();
        uint8_t nf = 0u;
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
            ++nf;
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
            ++nf;
            const uint8_t fcnt = tbl.sq_count[static_cast<size_t>(fsq)];
            const auto& flst   = tbl.sq_updates[static_cast<size_t>(fsq)];
            for (uint8_t i = 0; i < fcnt; ++i) {
                eff[flst[i].pat] = static_cast<uint16_t>(eff[flst[i].pat] + (flst[i].pow3 << 1));
            }
        }
#endif
        out_nf = nf;
    }

    // L1-resident 8 -> 8 (SCReLU) -> 1 residual head (bit-exact NEON & scalar, v1/v2 only).
    template <typename TabT>
    static inline int32_t eval_nl_head(const TabT& tab, const int32_t g[kNumGroups]) noexcept {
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

    static inline int32_t v3_linear_q3_from_eff(const StageTableV3& tab,
                                                const uint16_t eff[kNumPatterns],
                                                uint8_t disc_p) noexcept {
        const int8_t*  w8  = tab.w_i8;
        const int16_t* w16 = tab.w_i16;
        int32_t sum_i8_a = 0;
        int32_t sum_i8_b = 0;
        int32_t sum_i8_c = 0;
        int32_t sum_i16  = 0;
        for (int p = 0;  p < 8;  ++p) sum_i8_a += w8[kV3I8Off[p < 4 ? 0 : 1] + eff[p]];
        for (int p = 8;  p < 12; ++p) sum_i8_b += w8[kV3I8Off[2]  + eff[p]];
        for (int p = 12; p < 16; ++p) sum_i8_a += w8[kV3I8Off[3]  + eff[p]];
        for (int p = 16; p < 24; ++p) sum_i8_a += w8[kV3I8Off[4]  + eff[p]];
        for (int p = 24; p < 28; ++p) sum_i8_b += w8[kV3I8Off[5]  + eff[p]];
        for (int p = 28; p < 32; ++p) sum_i8_c += w8[kV3I8Off[6]  + eff[p]];
        for (int p = 32; p < 36; ++p) sum_i8_c += w8[kV3I8Off[7]  + eff[p]];
        for (int p = 36; p < 40; ++p) sum_i8_c += w8[kV3I8Off[8]  + eff[p]];
        for (int p = 40; p < 44; ++p) sum_i8_c += w8[kV3I8Off[9]  + eff[p]];
        for (int p = 44; p < 46; ++p) sum_i8_c += w8[kV3I8Off[10] + eff[p]];
        for (int p = 46; p < 48; ++p) sum_i16  += w16[kV3I16Off[11] + eff[p]];
        for (int p = 48; p < 52; ++p) sum_i16  += w16[kV3I16Off[12] + eff[p]];
        for (int p = 52; p < 56; ++p) sum_i16  += w16[kV3I16Off[13] + eff[p]];
        for (int p = 56; p < 60; ++p) sum_i8_a += w8[kV3I8Off[14] + eff[p]];
        for (int p = 60; p < 64; ++p) sum_i8_c += w8[kV3I8Off[15] + eff[p]];
        return tab.linear_bias + sum_i16
             + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_a) << tab.stage_shift_a)
             + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_b) << tab.stage_shift_b)
             + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_c) << tab.stage_shift_c)
             + static_cast<int32_t>(tab.surplus[disc_p]);
    }

    inline int16_t eval_linear_from_eff(int ply, const uint16_t eff[kNumPatterns], uint8_t disc_p) const noexcept {
        const auto& tab = weights_->stages[static_cast<size_t>(stage_idx(ply))];
        if constexpr (PatternVer == 3) {
            const int32_t total_q3 = v3_linear_q3_from_eff(tab, eff, disc_p);
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        } else {
            const int16_t*  wp = tab.w;
            const uint32_t* wo = tables().w_off.data();
            int32_t s0 = tab.linear_bias, s1 = 0, s2 = 0, s3 = 0;
            if constexpr (kHasSurplus) {
                s0 += static_cast<int32_t>(tab.surplus[disc_p]);
            } else {
                (void)disc_p;
            }
            for (int p = 0; p < kNumPatterns; p += 4) {
                s0 += static_cast<int32_t>(wp[wo[p + 0] + eff[p + 0]]);
                s1 += static_cast<int32_t>(wp[wo[p + 1] + eff[p + 1]]);
                s2 += static_cast<int32_t>(wp[wo[p + 2] + eff[p + 2]]);
                s3 += static_cast<int32_t>(wp[wo[p + 3] + eff[p + 3]]);
            }
            const int32_t sum = (s0 + s1) + (s2 + s3);
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(sum + 4), -SCORE_MAX, SCORE_MAX));
        }
    }

    inline int16_t eval_score_from_eff(int ply, const uint16_t eff[kNumPatterns],
                                       uint8_t disc_p, uint8_t disc_o,
                                       uint64_t P, uint64_t O,
                                       uint8_t pmask) const noexcept {
        const auto& tab = weights_->stages[static_cast<size_t>(stage_idx(ply))];
        if constexpr (PatternVer == 3) {
            int32_t total_q3 = v3_linear_q3_from_eff(tab, eff, disc_p);
            uint8_t pot_idx = 32u, stab_idx = 16u;
#if defined(__ARM_NEON) || defined(__aarch64__)
            compute_pot_and_estab_idx_neon(P, O, pot_idx, stab_idx);
#else
            compute_pot_and_estab_idx_scalar(P, O, pot_idx, stab_idx);
#endif
            total_q3 += static_cast<int32_t>(tab.parity_lut[pmask])
                      + static_cast<int32_t>(tab.potmob_diff[pot_idx])
                      + static_cast<int32_t>(tab.edge_stab_diff[stab_idx]);
            if (use_nl_head_) {
                if (weights_->has_folded_fm8()) {
                    total_q3 += eval_folded_fm_q3_from_eff(
                        weights_->fm_table8[0], stage_idx(ply), eff, disc_p, pmask, pot_idx, stab_idx);
                } else if (weights_->has_folded_fm16()) {
                    total_q3 += eval_folded_fm_q3_from_eff(
                        weights_->fm_table[0], stage_idx(ply), eff, disc_p, pmask, pot_idx, stab_idx);
                } else if (tab.qb_enabled) {
                    total_q3 += eval_quad_bilinear_q3(tab, eff, pmask, disc_p, disc_o);
                }
            }
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        } else {
            (void)disc_o; (void)P; (void)O; (void)pmask;
            const int16_t*  wp = tab.w;
            const uint32_t* wo = tables().w_off.data();

            if (!use_nl_head_ || !tab.nl_enabled) {
                if constexpr (kPrefetchDist > 0) {
                    for (int p = 0; p < kPrefetchDist * 4 && p < kNumPatterns; ++p) {
                        __builtin_prefetch(wp + wo[p] + eff[p], 0, kPrefetchLoc);
                    }
                }
                int32_t s0 = tab.linear_bias, s1 = 0, s2 = 0, s3 = 0;
                if constexpr (kHasSurplus) {
                    s0 += static_cast<int32_t>(tab.surplus[disc_p]);
                } else {
                    (void)disc_p;
                }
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
            if constexpr (kHasSurplus) {
                lin_q3 += static_cast<int32_t>(tab.surplus[disc_p]);
            } else {
                (void)disc_p;
            }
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
    }

    inline EvalOutput eval_full_with_sigma(int ply, const uint16_t eff[kNumPatterns],
                                           uint8_t disc_p, uint8_t disc_o,
                                           uint64_t P, uint64_t O,
                                           uint8_t pmask) const noexcept {
        const int16_t sc = eval_score_from_eff(ply, eff, disc_p, disc_o, P, O, pmask);
        uint16_t sig = 0u;
        if (use_sigma_) {
            const uint8_t*  vp  = weights_->var_ptr(stage_idx(ply));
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

#if defined(__ARM_NEON) || defined(__aarch64__)
    inline uint16_t compute_sigma_from_regs(int ply, const uint16x8_t v[kNumNeonRegs]) const noexcept {
        const uint8_t* vp = weights_->var_ptr(stage_idx(ply));
        const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
        const uint64_t q0_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 1);
        const uint64_t q3_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[3]), 1);
        const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
        const uint64_t q4_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 1);
        const uint64_t q5_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[5]), 0);
        const uint64_t q5_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[5]), 1);
        uint32_t var_sum = 0u;
        if constexpr (PatternVer == 3) {
            (void)q3_hi; (void)q4_lo; (void)q4_hi; (void)q5_lo;
            const uint64_t q6_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[6]), 0);
            const uint64_t q6_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[6]), 1);
            var_sum = sum4_same_type_u8(vp + 0u,      q0_lo)
                    + sum4_same_type_u8(vp + 59049u,  q0_hi)
                    + static_cast<uint32_t>(vp[118098u + static_cast<uint16_t>(q5_hi >> 32)])
                    + static_cast<uint32_t>(vp[118098u + static_cast<uint16_t>(q5_hi >> 48)])
                    + sum4_same_type_u8(vp + 124659u, q6_lo)
                    + sum4_same_type_u8(vp + 144342u, q6_hi);
        } else if constexpr (PatternVer == 2) {
            var_sum = sum4_same_type_u8(vp + 0u,      q0_lo)
                    + sum4_same_type_u8(vp + 59049u,  q0_hi)
                    + sum4_same_type_u8(vp + 118098u, q3_hi)
                    + sum4_same_type_u8(vp + 137781u, q4_lo)
                    + sum4_same_type_u8(vp + 144342u, q4_hi)
                    + sum4_same_type_u8(vp + 150903u, q5_lo)
                    + static_cast<uint32_t>(vp[157464u + static_cast<uint16_t>(q5_hi)])
                    + static_cast<uint32_t>(vp[157464u + static_cast<uint16_t>(q5_hi >> 16)]);
        } else {
            const uint64_t q1_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[1]), 0);
            var_sum = sum4_same_type_u8(vp + 0u,      q0_lo)
                    + sum4_same_type_u8(vp + 59049u,  q0_hi)
                    + sum4_same_type_u8(vp + 118098u, q1_lo)
                    + sum4_same_type_u8(vp + 137781u, q3_hi)
                    + sum4_same_type_u8(vp + 157464u, q4_lo)
                    + sum4_same_type_u8(vp + 164025u, q4_hi)
                    + sum4_same_type_u8(vp + 170586u, q5_lo)
                    + static_cast<uint32_t>(vp[177147u + static_cast<uint16_t>(q5_hi)])
                    + static_cast<uint32_t>(vp[177147u + static_cast<uint16_t>(q5_hi >> 16)]);
        }
        if (var_sum == 0u) return 0u;
        const uint32_t lut_i = std::clamp<uint32_t>((var_sum + 4u) >> 3, 1u, 255u);
        return p2core_sqrt_lut()[lut_i];
    }

    inline EvalOutput eval_full_with_sigma_from_regs(int ply, const uint16x8_t v[kNumNeonRegs],
                                                     uint8_t disc_p, uint8_t disc_o,
                                                     uint64_t P, uint64_t O,
                                                     uint8_t pmask) const noexcept {
        const int16_t sc  = eval_score_from_regs(ply, v, disc_p, disc_o, P, O, pmask);
        const uint16_t sig = use_sigma_ ? compute_sigma_from_regs(ply, v) : 0u;
        return EvalOutput{sc, sig};
    }
#endif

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
        const std::array<BaseDef, kNumTypes> bases = (PatternVer == 3)
            ? std::array<BaseDef, kNumTypes>{{
                // G0 (8): Edge+2X (4, var) + Edge+2C (4, var)
                {10, 0, 1, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,1),c(1,6)}},
                {10, 0, 1, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,2),c(1,5)}},
                // G1 (8): CornerCross10 (4) + Corner3x3+Diag (4)
                {10, 1, 0, {c(0,0),c(1,1),c(2,2),c(3,3),c(0,1),c(1,0),c(1,2),c(2,1),c(2,3),c(3,2)}},
                {10, 1, 0, {c(0,0),c(0,1),c(0,2),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(2,2),c(3,3)}},
                // G2 (8): Corner2x5 (8)
                {10, 2, 0, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(1,0),c(1,1),c(1,2),c(1,3),c(1,4)}},
                // G3 (8): Corner10_tri (4) + Inner3x3+Corner (4)
                {10, 3, 0, {c(0,0),c(0,1),c(0,2),c(0,3),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(3,0)}},
                {10, 3, 0, {c(0,0),c(1,1),c(1,2),c(1,3),c(2,1),c(2,2),c(2,3),c(3,1),c(3,2),c(3,3)}},
                // G4 (8): Line2+2C (4) + Line3+2B (4)
                {10, 4, 0, {c(1,0),c(1,1),c(1,2),c(1,3),c(1,4),c(1,5),c(1,6),c(1,7),c(0,1),c(0,6)}},
                {10, 4, 0, {c(2,0),c(2,1),c(2,2),c(2,3),c(2,4),c(2,5),c(2,6),c(2,7),c(1,0),c(1,7)}},
                // G5 (8): Line4+2B (4) + Diag8+Center2 (2) + Center2x4 (2, var, i16)
                {10, 5, 0, {c(3,0),c(3,1),c(3,2),c(3,3),c(3,4),c(3,5),c(3,6),c(3,7),c(2,0),c(2,7)}},
                {10, 5, 0, {c(0,0),c(1,1),c(2,2),c(3,3),c(4,4),c(5,5),c(6,6),c(7,7),c(3,4),c(4,3)}},
                { 8, 5, 1, {c(2,3),c(2,4),c(3,3),c(3,4),c(4,3),c(4,4),c(5,3),c(5,4),0,0}},
                // G6 (8): Diag7+2Corner (4, var, i16) + Diag6+2C (4, var, i16)
                { 9, 6, 1, {c(0,1),c(1,2),c(2,3),c(3,4),c(4,5),c(5,6),c(6,7),c(0,0),c(7,7),0}},
                { 8, 6, 1, {c(0,2),c(1,3),c(2,4),c(3,5),c(4,6),c(5,7),c(0,1),c(6,7),0,0}},
                // G7 (8): Edge+2M (4) + MidWedge10 (4)
                {10, 7, 0, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,3),c(1,4)}},
                {10, 7, 0, {c(1,2),c(1,3),c(1,4),c(1,5),c(2,1),c(2,2),c(2,3),c(2,4),c(2,5),c(2,6)}}
            }}
            : std::array<BaseDef, kNumTypes>{{
                // Group 0 (8 inst): Edge+2X (4) + Edge+2C (4)
                {10, 0, 1, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,1),c(1,6)}},
                {10, 0, 1, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,2),c(1,5)}},
                // Group 1 (8 inst): v1=Corner3x3(4) / v2=CornerCross10(4) + Corner3x3+Diag(4)
                (PatternVer == 1
                    ? BaseDef{ 9, 1, 1, {c(0,0),c(0,1),c(0,2),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(2,2),0}}
                    : BaseDef{10, 1, 0, {c(0,0),c(1,1),c(2,2),c(3,3),c(0,1),c(1,0),c(1,2),c(2,1),c(2,3),c(3,2)}}),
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
                // Group 7 (8 inst): Diag5 (4) + v1=Diag4(4) / v2=MidWedge10(4)
                { 5, 7, 0, {c(0,3),c(1,4),c(2,5),c(3,6),c(4,7),0,0,0,0,0}},
                (PatternVer == 1
                    ? BaseDef{ 4, 7, 0, {c(0,4),c(1,5),c(2,6),c(3,7),0,0,0,0,0,0}}
                    : BaseDef{10, 7, 0, {c(1,2),c(1,3),c(1,4),c(1,5),c(2,1),c(2,2),c(2,3),c(2,4),c(2,5),c(2,6)}})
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
                        tbl.delta_pow3[sq][static_cast<size_t>(pat_idx)] = static_cast<uint16_t>(pow3_arr[i]);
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
        if constexpr (PatternVer == 3) {
            for (int p = 0; p < kNumPatterns; ++p) {
                const auto& ps = tbl.pats[static_cast<size_t>(p)];
                tbl.v3_pat_i8_off[static_cast<size_t>(p)] = kV3I8Off[ps.type_id];
                for (int i = 0; i < ps.num_cells; ++i) {
                    tbl.sq_pat64_mask[ps.cells[i]] |= (1ULL << p);
                }
            }
            for (int p = 46; p < 56; ++p) {
                tbl.v3_pat_i16_off[static_cast<size_t>(p - 46)] = kV3I16Off[tbl.pats[static_cast<size_t>(p)].type_id];
            }
            for (int k = 0; k < kFmNumPatInsts; ++k) {
                const auto& ps = tbl.pats[kFmPatIdx[static_cast<size_t>(k)]];
                const int n8 = std::min<int>(ps.num_cells, 8);
                for (int i = 0; i < n8; ++i) {
                    tbl.sq_fm16_mask[ps.cells[i]] |= static_cast<uint16_t>(1u << k);
                }
            }
        }
        return tbl;
    }

    static constexpr int kMaxStackDepth = 96; // 60 plies + generous pass margin
    struct alignas(64) EvalFrame {
        alignas(16) uint16_t idx[kNumPatterns]{};
        uint8_t  stm    = 0u;
        uint8_t  p_cnt  = 0u;
        uint8_t  o_cnt  = 0u;
        uint8_t  parity = 0u;
        uint64_t cur_P  = 0ULL;
        uint64_t cur_O  = 0ULL;
    };
    static_assert(sizeof(EvalFrame) == 192, "EvalFrame must remain 192 bytes");

    std::shared_ptr<const Weights> weights_;
    int  num_stages_  = kDefaultStages;
    bool use_nl_head_ = true;
    bool use_sigma_   = true;
    EvalFrame stack_[kMaxStackDepth]{};
    int sp_ = 0;
    int overflow_depth_ = 0;
};

using P2CoreEval   = P2CoreEvalBase<1>;
using P2CoreV2Eval = P2CoreEvalBase<2>;
using P2CoreV3Eval = P2CoreEvalBase<3>;

} // namespace p2c::eval
