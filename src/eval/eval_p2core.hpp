#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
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
    constexpr uint64_t kPrime = 0x100000001B3ULL;
    while (len >= 8u) {
        h = (h ^ static_cast<uint64_t>(p[0])) * kPrime;
        h = (h ^ static_cast<uint64_t>(p[1])) * kPrime;
        h = (h ^ static_cast<uint64_t>(p[2])) * kPrime;
        h = (h ^ static_cast<uint64_t>(p[3])) * kPrime;
        h = (h ^ static_cast<uint64_t>(p[4])) * kPrime;
        h = (h ^ static_cast<uint64_t>(p[5])) * kPrime;
        h = (h ^ static_cast<uint64_t>(p[6])) * kPrime;
        h = (h ^ static_cast<uint64_t>(p[7])) * kPrime;
        p += 8;
        len -= 8u;
    }
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kPrime;
    }
    return h;
}

template <int PatternVer = 1, bool CanonD4 = false>
class P2CoreEvalBase {
public:
    static_assert(PatternVer >= 1 && PatternVer <= 4,
                  "P2CoreEvalBase supports PatternVer 1, 2, 3, or 4");
    static_assert(!CanonD4 || PatternVer == 3,
                  "CanonD4 is supported only for PatternVer == 3");
    static constexpr int  kPatternVer         = PatternVer;
    static constexpr bool kCanonD4            = CanonD4;
    static constexpr bool kHasSurplus         = (PatternVer >= 2);
    static constexpr bool kHasGlobalFeats     = (PatternVer >= 3);
    static constexpr bool kHasQuadBilinear    = (PatternVer == 3 && !CanonD4);
    static constexpr int  kSurplusStates      = 65;
    static constexpr int  kParityStates       = 16;
    static constexpr int  kPotMobStates       = 65;
    static constexpr int  kEdgeStabStates     = 33;
    static constexpr int  kQuadBilinearDim    = 8;

    static constexpr bool kIncremental        = true;
    static constexpr bool kHasSigma           = true;
    static constexpr bool kHasFastGate        = (PatternVer >= 3);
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
    static constexpr int kNumTypes       = (PatternVer == 4) ? 10 : 16;
    static constexpr int kNumGroups      = (PatternVer == 4) ? 5 : 8;
    static constexpr int kGroupSize      = 8;
    static constexpr int kNumPatterns    = kNumGroups * kGroupSize; // v1..v3: 64, v4: 40
    static constexpr int kNumNeonRegs    = (PatternVer == 4) ? 5 : 8; // 40/8=5 or 64/8=8 Q-regs
    static constexpr int kMaxSqPats      = (PatternVer == 4) ? 16 : ((PatternVer == 1) ? 24 : 32);

    // Total state counts:
    //   v1: 370,656 | v2: 468,990 | v3: 800,442 | v4: 341,172 (5x59049 + 4x6561 + 19683)
    static constexpr int kTotalStates    = (PatternVer == 1) ? 370656
                                         : ((PatternVer == 2) ? 468990
                                         : ((PatternVer == 3) ? 800442 : 341172));
    static constexpr auto make_type_off() noexcept {
        if constexpr (PatternVer == 1) {
            return std::array<uint32_t, kNumTypes>{
                0u, 59049u, 118098u, 137781u, 196830u, 255879u, 314928u, 334611u,
                341172u, 347733u, 354294u, 360855u, 367416u, 369603u, 370332u, 370575u};
        } else if constexpr (PatternVer == 2) {
            return std::array<uint32_t, kNumTypes>{
                0u, 59049u, 118098u, 177147u, 236196u, 295245u, 354294u, 373977u,
                380538u, 387099u, 393660u, 400221u, 406782u, 408969u, 409698u, 409941u};
        } else if constexpr (PatternVer == 3) {
            return std::array<uint32_t, kNumTypes>{
                0u, 59049u, 118098u, 177147u, 236196u, 295245u, 354294u, 413343u,
                472392u, 531441u, 590490u, 649539u, 656100u, 675783u, 682344u, 741393u};
        } else {
            return std::array<uint32_t, kNumTypes>{
                0u, 59049u, 118098u, 177147u, 236196u, 295245u, 301806u, 308367u, 314928u, 321489u};
        }
    }
    static constexpr std::array<uint32_t, kNumTypes> kTypeOff = make_type_off();

    // v3/v4 mixed int8 / int16 table layout:
    //   v3: 13 x 10-cell int8 = 767,637 B; 3 x int16 = 32,805 entries
    //   v4:  5 x 10-cell int8 = 295,245 B; 5 x int16 = 45,927 entries
    static constexpr int kV3NumI8States  = (PatternVer == 4) ? (5 * 59049) : (13 * 59049);
    static constexpr int kV3NumI16States = (PatternVer == 4) ? (4 * 6561 + 19683) : (6561 + 19683 + 6561);
    static constexpr auto make_v3_i8_off() noexcept {
        if constexpr (PatternVer == 4) {
            return std::array<uint32_t, kNumTypes>{
                0u, 59049u, 118098u, 177147u, 236196u, 0u, 0u, 0u, 0u, 0u};
        } else {
            return std::array<uint32_t, kNumTypes>{
                0u, 59049u, 118098u, 177147u, 236196u, 295245u, 354294u, 413343u,
                472392u, 531441u, 590490u, 0u, 0u, 0u, 649539u, 708588u};
        }
    }
    static constexpr auto make_v3_i16_off() noexcept {
        if constexpr (PatternVer == 4) {
            return std::array<uint32_t, kNumTypes>{
                0u, 0u, 0u, 0u, 0u, 0u, 6561u, 13122u, 19683u, 26244u};
        } else {
            return std::array<uint32_t, kNumTypes>{
                0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
                0u, 0u, 0u, 0u, 6561u, 26244u, 0u, 0u};
        }
    }
    static constexpr std::array<uint32_t, kNumTypes> kV3I8Off  = make_v3_i8_off();
    static constexpr std::array<uint32_t, kNumTypes> kV3I16Off = make_v3_i16_off();
    static constexpr uint8_t kV3FlagStageShifts = 1u; // P2CoreHeader::reserved[0] bit 0
    static constexpr uint8_t kV3FlagFoldedFm    = 2u; // P2CoreHeader::reserved[0] bit 1 (k=16)
    static constexpr uint8_t kV3FlagFoldedFm8   = 4u; // P2CoreHeader::reserved[0] bit 2 (k=8)
    static constexpr uint8_t kV3FlagFoldedFmV2  = 8u; // P2CoreHeader::reserved[0] bit 3 (Stage-modulated Pairwise+Linear head)
    static constexpr uint8_t kV3FlagDualScrelu   = 16u;     // P2CoreHeader::reserved[0] bit 4 (H=16 Dual-SCReLU + optional Exact Mobility)
    static constexpr uint8_t kV3FlagDualScrelu32 = 32u;     // P2CoreHeader::reserved[0] bit 5 (H=32 Dual-SCReLU)
    static constexpr uint8_t kV3FlagDualScreluL2   = 64u;   // P2CoreHeader::reserved[0] bit 6 (requires DS32: L1(64)->L2(16)->1 + Skip)
    static constexpr uint8_t kV3FlagDualScreluPat8 = 128u;  // P2CoreHeader::reserved[0] bit 7 (requires DS32 & V3: +T8,T9,T13)
    static constexpr int     kMobStates         = 32;      // Exact legal move count clamped to [0..31]
    static constexpr int     kMobDiffStates     = 65;      // 32 + my_mob - opp_mob in [1..63] subset of [0..64]
    static constexpr int     kFmRank            = 16; // k = 16 (2 NEON int16x8_t regs)
    static constexpr int     kFmNumTypes        = 5;  // v3: T0,T3,T7,T10,T11 | v4: T0,T1,T4,T7,T8
    static constexpr int     kFmStatesPerType   = 6561; // 3^8
    static constexpr int     kFmTotalPatStates  = kFmNumTypes * kFmStatesPerType; // 32,805
    static constexpr int     kFmNumPatInsts     = 16;   // 4 + 4 + 4 + 2 + 2
    static constexpr float   kFmScaleV          = 64.0f;   // int8_t [-127, 127] -> [-1.984, +1.984]
    static constexpr float   kFmScaleAlpha      = 1024.0f; // int16_t [-4096, 4096] -> [-4.0, +4.0]
    static constexpr float   kFmScaleGamma      = 2048.0f; // int16_t [-4096, 4096] -> [-2.0, +2.0] (no 0.5 factor)
    static constexpr float   kFmScaleBeta       = 1024.0f; // int16_t [-4096, 4096] -> [-4.0, +4.0]
    static constexpr std::array<int, kFmNumTypes> kFmSrcType = (PatternVer == 4)
        ? std::array<int, kFmNumTypes>{0, 1, 4, 7, 8}
        : std::array<int, kFmNumTypes>{0, 3, 7, 10, 11};
    static constexpr std::array<int, kFmNumPatInsts> kFmPatIdx = (PatternVer == 4)
        ? std::array<int, kFmNumPatInsts>{0, 1, 2, 3, 4, 5, 6, 7, 20, 21, 22, 23, 32, 33, 34, 35}
        : std::array<int, kFmNumPatInsts>{0, 1, 2, 3, 12, 13, 14, 15, 32, 33, 34, 35, 44, 45, 46, 47};

    __attribute__((always_inline)) static inline uint32_t fast_mod_6561(uint16_t x) noexcept {
        // Exact for all x in [0, 59048]: floor(x / 6561) == (x * 20457) >> 27
        const uint32_t ux = static_cast<uint32_t>(x);
        const uint32_t q  = (ux * 20457u) >> 27;
        return ux - q * 6561u;
    }

    // Phase E37-B: Zero-LUT D4 triangular canonical compression constants & arithmetic indexers (V3)
    static constexpr int kV3CanonI8States  = 417960;
    static constexpr int kV3CanonI16States = 6561 + 19683 + 6561; // 32,805
    static constexpr std::array<uint32_t, 16> kV3CanonI8Off = {
        0u, 29646u, 59292u, 89910u, 120528u, 179577u, 209466u, 240084u,
        269730u, 299376u, 329022u, 0u, 0u, 0u, 358668u, 388314u
    };

    struct alignas(64) CanonStageTableV3 {
        int8_t  w_i8[kV3CanonI8States]{};         // 417,960 B
        int16_t w_i16[kV3CanonI16States]{};       //  65,610 B -> 483,570
        int16_t surplus[kSurplusStates]{};        //     130 B -> 483,700
        int16_t parity_lut[kParityStates]{};      //      32 B -> 483,732
        int16_t potmob_diff[kPotMobStates]{};     //     130 B -> 483,862
        int16_t edge_stab_diff[kEdgeStabStates]{};//      66 B -> 483,928
        int32_t linear_bias = 0;                  //       4 B -> 483,932
        uint8_t stage_shift_a = 7u;               //       1 B
        uint8_t stage_shift_b = 6u;               //       1 B
        uint8_t stage_shift_c = 6u;               //       1 B -> 483,935
        uint8_t tail_pad[33]{};                   //      33 B -> 483,968 B (472.625 KiB)
    };
    static_assert(sizeof(CanonStageTableV3) == 483968 && sizeof(CanonStageTableV3) % 64 == 0,
                  "CanonStageTableV3 must be 483,968 bytes (64B-aligned)");

    __attribute__((always_inline)) static inline uint32_t canon_lr5(uint16_t x) noexcept {
        const uint32_t L = x & 0xFFu;
        const uint32_t R = x >> 8;
        const uint32_t a = (L < R) ? L : R;
        const uint32_t b = (L < R) ? R : L;
        return ((b * (b + 1u)) >> 1) + a; // [0, 29645]
    }
    __attribute__((always_inline)) static inline uint32_t canon_f4lr3(uint16_t x) noexcept {
        const uint32_t ux  = static_cast<uint32_t>(x);
        const uint32_t R   = (ux * 61371u) >> 27;   // exact ux / 2187
        const uint32_t rem = ux - R * 2187u;        // [0, 2186]
        const uint32_t L   = (rem * 3237u) >> 18;   // exact rem / 81
        const uint32_t F   = rem - L * 81u;         // [0, 80]
        const uint32_t a   = (L < R) ? L : R;
        const uint32_t b   = (L < R) ? R : L;
        return ((((b * (b + 1u)) >> 1) + a) * 81u) + F; // [0, 30617]
    }
    __attribute__((always_inline)) static inline uint32_t canon_f2lr4(uint16_t x) noexcept {
        const uint32_t ux  = static_cast<uint32_t>(x);
        const uint32_t R   = static_cast<uint32_t>((static_cast<uint64_t>(ux) * 92057ULL) >> 26); // exact ux / 729
        const uint32_t rem = ux - R * 729u;         // [0, 728]
        const uint32_t L   = (rem * 7282u) >> 16;   // exact rem / 9
        const uint32_t F   = rem - L * 9u;          // [0, 8]
        const uint32_t a   = (L < R) ? L : R;
        const uint32_t b   = (L < R) ? R : L;
        return ((((b * (b + 1u)) >> 1) + a) * 9u) + F; // [0, 29888]
    }

    static constexpr std::array<uint8_t, 243> make_canon_mod81() noexcept {
        std::array<uint8_t, 243> a{};
        for (int i = 0; i < 243; ++i) a[static_cast<size_t>(i)] = static_cast<uint8_t>(i % 81);
        return a;
    }
    static constexpr std::array<uint16_t, 243> make_canon_rev_mod81() noexcept {
        std::array<uint16_t, 243> a{};
        for (int r = 0; r < 243; ++r) {
            const int d7 = r % 3;
            const int d6 = (r / 3) % 3;
            const int d5 = (r / 9) % 3;
            const int d4 = (r / 27) % 3;
            a[static_cast<size_t>(r)] = static_cast<uint16_t>(d4 * 81 + d5 * 243 + d6 * 729 + d7 * 2187);
        }
        return a;
    }
    static constexpr std::array<uint16_t, 81> make_canon_t3_f8() noexcept {
        std::array<uint16_t, 81> a{};
        for (int f = 0; f < 81; ++f) {
            a[static_cast<size_t>(f)] = static_cast<uint16_t>((f % 3) * 1 + ((f / 3) % 3) * 81);
        }
        return a;
    }
    static constexpr std::array<uint16_t, 27> make_canon_t3_l8() noexcept {
        std::array<uint16_t, 27> a{};
        for (int l = 0; l < 27; ++l) {
            a[static_cast<size_t>(l)] = static_cast<uint16_t>((l % 3) * 3 + ((l / 3) % 3) * 9 + ((l / 9) % 3) * 243);
        }
        return a;
    }
    static constexpr std::array<uint16_t, 27> make_canon_t3_r8() noexcept {
        std::array<uint16_t, 27> a{};
        for (int r = 0; r < 27; ++r) {
            a[static_cast<size_t>(r)] = static_cast<uint16_t>((r % 3) * 27 + ((r / 3) % 3) * 729 + ((r / 9) % 3) * 2187);
        }
        return a;
    }
    static inline constexpr std::array<uint8_t,  243> kCanonMod81    = make_canon_mod81();
    static inline constexpr std::array<uint16_t, 243> kCanonRevMod81 = make_canon_rev_mod81();
    static inline constexpr std::array<uint16_t,  81> kCanonT3F8     = make_canon_t3_f8();
    static inline constexpr std::array<uint16_t,  27> kCanonT3L8     = make_canon_t3_l8();
    static inline constexpr std::array<uint16_t,  27> kCanonT3R8     = make_canon_t3_r8();

    __attribute__((always_inline)) static inline uint32_t fm_idx_lr5(uint16_t x) noexcept {
        if constexpr (CanonD4) {
            return static_cast<uint32_t>(kCanonMod81[x & 0xFFu]) + static_cast<uint32_t>(kCanonRevMod81[x >> 8]);
        } else {
            return fast_mod_6561(x);
        }
    }
    __attribute__((always_inline)) static inline uint32_t fm_idx_t3(uint16_t x) noexcept {
        if constexpr (CanonD4) {
            const uint32_t ux  = static_cast<uint32_t>(x);
            const uint32_t R   = (ux * 61371u) >> 27;
            const uint32_t rem = ux - R * 2187u;
            const uint32_t L   = (rem * 3237u) >> 18;
            const uint32_t F   = rem - L * 81u;
            return static_cast<uint32_t>(kCanonT3F8[F])
                 + static_cast<uint32_t>(kCanonT3L8[L])
                 + static_cast<uint32_t>(kCanonT3R8[R]);
        } else {
            return fast_mod_6561(x);
        }
    }
    static inline uint8_t mob_idx(uint64_t moves) noexcept {
        const int c = bb::popcount(moves);
        return static_cast<uint8_t>(c < kMobStates ? c : (kMobStates - 1));
    }
    static constexpr bool v3_is_i16_type(int tid) noexcept {
        if constexpr (PatternVer == 4) {
            return tid >= 5;
        } else {
            return tid == 11 || tid == 12 || tid == 13;
        }
    }
    static constexpr int v3_group_of_type(int tid) noexcept {
        if constexpr (PatternVer == 4) {
            if (tid == 0 || tid == 1 || tid == 2) return 0; // Group A: Edge+2X, Corner3x3+Diag, Corner2x5
            if (tid == 3) return 1;                         // Group B: Corner10_tri
            if (tid == 4) return 2;                         // Group C: Line2+2C
            return -1;                                      // int16: types 5..9
        } else {
            if (tid == 0 || tid == 1 || tid == 3 || tid == 4 || tid == 14) return 0; // Group A: 5 types, 24 inst
            if (tid == 2 || tid == 5) return 1;                                      // Group B: 2 types, 8 inst
            if (tid == 6 || tid == 7 || tid == 8 || tid == 9 || tid == 10 || tid == 15) return 2; // Group C: 6 types, 22 inst
            return -1; // int16: types 11, 12, 13 (3 types, 10 inst)
        }
    }
    static constexpr int v3_scale_from_shift(uint8_t shift) noexcept {
        return 1024 >> shift; // shift in {4,5,6,7} -> {64,32,16,8}/disc
    }
    static constexpr int v3_scale_per_disc(int tid) noexcept {
        if constexpr (PatternVer == 4) {
            if (tid >= 5) return 1024;
            if (tid <= 2) return 8;
            return 16;
        } else {
            if (tid == 11 || tid == 12 || tid == 13) return 1024;
            if (tid == 0 || tid == 1 || tid == 3 || tid == 4 || tid == 14) return 8;
            return 16;
        }
    }

    // Split uint8_t var states:
    //   v1: 8 S1 types, 30 instances = 183,708
    //   v2: 7 S1 types, 26 instances = 164,025 (CornerCross10 has_var=0)
    //   v3: 5 S1 types, 18 instances = 150,903 (Edge+2X/2C, Center2x4, Diag7+2Corner, Diag6+2C)
    //   v4: 5 S1 types, 18 instances =  98,415 (Edge+2X, Line3, Line4, Center2x4, Diag7+2Cnr)
    static constexpr int kVarTypes       = (PatternVer == 1) ? 8 : ((PatternVer == 2) ? 7 : 5);
    static constexpr int kVarInsts       = (PatternVer == 1) ? 30 : ((PatternVer == 2) ? 26 : 18);
    static constexpr int kVarStates      = (PatternVer == 1) ? 183708
                                         : ((PatternVer == 2) ? 164025
                                         : ((PatternVer == 3) ? 150903 : 98415));

    static constexpr int kNlHidden       = 4;
    static constexpr int kWeightScaleQ3  = 1024; // 1 disc = 1024 (8 * SCORE_UNIT)
    static constexpr int kVarScaleQ6     = 64;   // 1 disc^2 = 64 units in uint8_t var

    static constexpr int stage_for_ply(int ply) noexcept {
        return EoFmEval::stage_for_ply(ply);
    }

    inline int stage_idx(int ply) const noexcept {
        if (__builtin_expect(num_stages_ == kMaxStages, 1)) {
            return (static_cast<unsigned>(ply) < static_cast<unsigned>(kMaxStages))
                ? ply : ((ply < 0) ? 0 : (kMaxStages - 1));
        }
        return stage_for_ply(ply);
    }

    struct alignas(64) PreInvertedState {
        alignas(64) uint16_t base[kNumPatterns]{};
        uint8_t  my_discs  = 0u;
        uint8_t  opp_discs = 0u;
        uint8_t  parity    = 0u;
        uint64_t P         = 0ULL;
        uint64_t O         = 0ULL;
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
        int8_t   w_i8[13 * 59049]{};                   // 767,637 B
        uint8_t  pad_i8[3]{};                          //       3 B -> 767,640
        int16_t  w_i16[6561 + 19683 + 6561]{};         //  65,610 B -> 833,250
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
    // v4: Lightweight L2/L3-resident 40-pattern model (5 x 10-cell int8 = 295,245 B; 5 x int16 = 91,854 B)
    //     Total: exact 387,520 B (378.44 KiB; 60 stages = 22.17 MiB).
    struct alignas(64) StageTableV4 {
        int8_t   w_i8[5 * 59049]{};                    // 295,245 B
        uint8_t  pad_i8[3]{};                          //       3 B -> 295,248
        int16_t  w_i16[4 * 6561 + 19683]{};            //  91,854 B -> 387,102
        int16_t  surplus[kSurplusStates]{};            //     130 B -> 387,232
        int16_t  parity_lut[kParityStates]{};          //      32 B -> 387,264
        int16_t  potmob_diff[kPotMobStates]{};         //     130 B -> 387,394
        int16_t  edge_stab_diff[kEdgeStabStates]{};    //      66 B -> 387,460
        int32_t  linear_bias = 0;                      //       4 B -> 387,464
        float    qb_w[kQuadBilinearDim]{};             //      32 B -> 387,496
        uint8_t  qb_enabled = 0;                       //       1 B -> 387,497
        uint8_t  stage_shift_a = 7u;                   //       1 B -> 387,498 (Group A: types 0,1,2)
        uint8_t  stage_shift_b = 6u;                   //       1 B -> 387,499 (Group B: type 3)
        uint8_t  stage_shift_c = 6u;                   //       1 B -> 387,500 (Group C: type 4)
        uint8_t  tail_pad[20]{};                       //      20 B -> 387,520 (378.4375 KiB)
    };
    static_assert(sizeof(StageTableV4) == 387520, "StageTableV4 must be exactly 387,520 bytes (378.4375 KiB)");
    template <typename TabT>
    static constexpr uint8_t v3_stage_shift_for_type(const TabT& tab, int tid) noexcept {
        const int g = v3_group_of_type(tid);
        if (g == 0) return tab.stage_shift_a;
        if (g == 1) return tab.stage_shift_b;
        if (g == 2) return tab.stage_shift_c;
        return 0u;
    }
    using StageTable = std::conditional_t<PatternVer == 1, StageTableV1,
                       std::conditional_t<PatternVer == 2, StageTableV2,
                       std::conditional_t<PatternVer == 3, StageTableV3, StageTableV4>>>;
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

    template <int Rank>
    struct alignas(64) FoldedFmV2HeadT {
        static constexpr int kRank = Rank;
        static constexpr int kHalf = Rank / 2;
        struct alignas(64) StageV2 {
            int16_t gamma[kHalf]{};
            int16_t beta[Rank]{};
            uint8_t pad[64 - 2 * (kHalf + Rank)]{};
        };
        static_assert(sizeof(StageV2) == 64, "StageV2 must be exactly 64 bytes (1 L1D cache line)");
        StageV2 stages[kMaxStages]{};
        uint8_t enabled = 0u;
        uint8_t pad[63]{};
    };
    using FoldedFmV2Head  = FoldedFmV2HeadT<16>;
    using FoldedFmV2Head8 = FoldedFmV2HeadT<8>;
    static_assert(sizeof(FoldedFmV2Head) == 3904 && sizeof(FoldedFmV2Head) % 64 == 0,
                  "FoldedFmV2Head(k=16) must be 3,904 bytes");
    static_assert(sizeof(FoldedFmV2Head8) == 3904 && sizeof(FoldedFmV2Head8) % 64 == 0,
                  "FoldedFmV2Head8(k=8) must be 3,904 bytes");

    template <int Rank>
    struct alignas(64) DualScreluTableT {
        static constexpr int kRank = Rank;
        struct alignas(64) StageDs {
            int16_t bias[kRank]{};                 // Q6 scale kFmScaleV=64, [-1024, 1024]
            int16_t w_pos[kRank]{};                // scale kFmScaleAlpha=1024, [-4096, 4096]
            int16_t w_neg[kRank]{};                // scale kFmScaleAlpha=1024, [-4096, 4096]
            int16_t lin_mymob[kMobStates]{};       //  64 B (Q3 scale 1024, [-32767, 32767])
            int16_t lin_oppmob[kMobStates]{};      //  64 B (Q3 scale 1024, [-32767, 32767])
            int16_t lin_mob_diff[kMobDiffStates]{};// 130 B (Q3 scale 1024, [-32767, 32767])
            static constexpr size_t kRawBytes =
                6u * static_cast<size_t>(kRank) + 2u * static_cast<size_t>(kMobStates + kMobStates + kMobDiffStates);
            uint8_t pad[(64u - (kRawBytes % 64u)) % 64u]{};
        };

        int8_t  v_pat[kFmNumTypes][kFmStatesPerType][kRank]{};
        int8_t  v_surplus[kSurplusStates][kRank]{};
        int8_t  v_parity[kParityStates][kRank]{};
        int8_t  v_potmob[kPotMobStates][kRank]{};
        int8_t  v_estab[kEdgeStabStates][kRank]{};
        int8_t  v_mymob[kMobStates][kRank]{};
        int8_t  v_oppmob[kMobStates][kRank]{};
        StageDs stages[kMaxStages]{};
        uint8_t stage_enabled[kMaxStages]{};
        uint8_t enabled       = 0u;
        uint8_t use_exact_mob = 1u;                            // 0 = Dual-SCReLU only, skip bb::get_moves!
        uint8_t pad[2]{};
    };
    using DualScreluTable   = DualScreluTableT<16>;
    using DualScreluTable32 = DualScreluTableT<32>;
    static_assert(sizeof(typename DualScreluTable::StageDs) == 384, "StageDs(H=16) must be 384 bytes");
    static_assert(sizeof(typename DualScreluTable32::StageDs) == 512, "StageDs(H=32) must be 512 bytes");
    static_assert(sizeof(DualScreluTable) == 551872 && sizeof(DualScreluTable) % 64 == 0,
                  "DualScreluTable(H=16) must be 551,872 bytes");
    static_assert(sizeof(DualScreluTable32) == 1088320 && sizeof(DualScreluTable32) % 64 == 0,
                  "DualScreluTable32(H=32) must be 1,088,320 bytes");

    static constexpr int kDsExtNumTypes = 3; // V3 only: T8 (Line3+2B), T9 (Line4+2B), T13 (Diag6+2C)
    static constexpr std::array<int, kDsExtNumTypes> kDsExtSrcType = {8, 9, 13};
    static constexpr int kDsL2Dim = 16;

    struct alignas(64) DualScreluL2Head {
        static constexpr int kInDim  = 64; // 32 pos + 32 neg
        static constexpr int kOutDim = 16;
        struct alignas(64) StageL2 {
            int8_t  w1[kOutDim][kInDim]{}; // 1,024 B (Q6 scale 64, [-127, 127])
            int16_t b1[kOutDim]{};         //    32 B (Q6 scale 64, [-1024, 1024])
            int16_t w2[kOutDim]{};         //    32 B (Q10 scale 1024, [-4096, 4096])
        }; // exact 1,088 B = 17 x 64 B cache lines
        StageL2 stages[kMaxStages]{};      // 65,280 B
        uint8_t stage_enabled[kMaxStages]{};//    60 B
        uint8_t enabled = 0u;              //      1 B
        uint8_t pad[3]{};                  //      3 B
    };
    static_assert(sizeof(typename DualScreluL2Head::StageL2) == 1088 && sizeof(typename DualScreluL2Head::StageL2) % 64 == 0,
                  "StageL2 must be 1,088 bytes");
    static_assert(sizeof(DualScreluL2Head) == 65344 && sizeof(DualScreluL2Head) % 64 == 0,
                  "DualScreluL2Head must be 65,344 bytes");

    struct alignas(64) DualScreluPatExt32 {
        static constexpr int kRank     = 32;
        static constexpr int kNumTypes = kDsExtNumTypes; // 3 (T8, T9, T13)
        int8_t  v_pat_ext[kNumTypes][kFmStatesPerType][kRank]{}; // 629,856 B
        uint8_t enabled = 0u;                                    //       1 B
        uint8_t pad[31]{};                                       //      31 B
    };
    static_assert(sizeof(DualScreluPatExt32) == 629888 && sizeof(DualScreluPatExt32) % 64 == 0,
                  "DualScreluPatExt32 must be 629,888 bytes");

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
        alignas(16) std::array<std::array<uint16_t, kNumPatterns>, 65> delta_pow3_x2{}; // row 64 is all-zero sentinel
    };

    __attribute__((always_inline)) static inline uint64_t ctz_or_64(uint64_t x) noexcept {
#if defined(__aarch64__)
        uint64_t r;
        __asm__("rbit %0, %1\n\tclz %0, %0" : "=&r"(r) : "r"(x));
        return r;
#else
        return x ? static_cast<uint64_t>(__builtin_ctzll(x)) : 64ULL;
#endif
    }

    __attribute__((always_inline)) static inline const PatternTables& tables() noexcept {
        return kTables;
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

    template <typename DsTable>
    static inline void symmetrize_dual_screlu(DsTable& ds) noexcept {
        static constexpr int kRank = DsTable::kRank;
        static constexpr uint8_t kParityCanon[kParityStates] = {
            0, 1, 1, 3, 1, 5, 3, 7, 1, 3, 5, 7, 3, 7, 7, 15
        };
        const auto& canon8 = fm_canon8_tables();
        uint32_t cnt[kFmStatesPerType]{};
        int32_t  sum[kFmStatesPerType]{};
        for (int ft = 0; ft < kFmNumTypes; ++ft) {
            std::fill(cnt, cnt + kFmStatesPerType, 0u);
            for (int s = 0; s < kFmStatesPerType; ++s) {
                ++cnt[canon8[static_cast<size_t>(ft)][static_cast<size_t>(s)]];
            }
            for (int f = 0; f < kRank; ++f) {
                std::fill(sum, sum + kFmStatesPerType, 0);
                for (int s = 0; s < kFmStatesPerType; ++s) {
                    const uint16_t c = canon8[static_cast<size_t>(ft)][static_cast<size_t>(s)];
                    sum[c] += ds.v_pat[ft][s][f];
                }
                for (int s = 0; s < kFmStatesPerType; ++s) {
                    const uint16_t c = canon8[static_cast<size_t>(ft)][static_cast<size_t>(s)];
                    const long avg = std::lround(static_cast<double>(sum[c]) / static_cast<double>(cnt[c]));
                    ds.v_pat[ft][s][f] = static_cast<int8_t>(std::clamp<long>(avg, -127L, 127L));
                }
            }
        }
        int32_t p_sum[kParityStates][kRank]{};
        uint32_t p_cnt[kParityStates]{};
        for (int m = 0; m < kParityStates; ++m) {
            const uint8_t c = kParityCanon[m];
            ++p_cnt[c];
            for (int f = 0; f < kRank; ++f) p_sum[c][f] += ds.v_parity[m][f];
        }
        for (int m = 0; m < kParityStates; ++m) {
            const uint8_t c = kParityCanon[m];
            const double inv = 1.0 / static_cast<double>(p_cnt[c]);
            for (int f = 0; f < kRank; ++f) {
                const long avg = std::lround(static_cast<double>(p_sum[c][f]) * inv);
                ds.v_parity[m][f] = static_cast<int8_t>(std::clamp<long>(avg, -127L, 127L));
            }
        }
    }

    static const std::array<std::array<uint16_t, kFmStatesPerType>, kDsExtNumTypes>& ds_ext_canon8_tables() noexcept {
        static const auto tbls = []() {
            std::array<std::array<uint16_t, kFmStatesPerType>, kDsExtNumTypes> out{};
            if constexpr (PatternVer == 3) {
                const auto& tbl = tables();
                uint32_t pow3_8[8];
                pow3_8[0] = 1u;
                for (int i = 1; i < 8; ++i) pow3_8[i] = pow3_8[i - 1] * 3u;
                for (int et = 0; et < kDsExtNumTypes; ++et) {
                    const auto& ts = tbl.types[static_cast<size_t>(kDsExtSrcType[static_cast<size_t>(et)])];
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
                        out[static_cast<size_t>(et)][s] = static_cast<uint16_t>(canon);
                    }
                }
            }
            return out;
        }();
        return tbls;
    }

    static inline void symmetrize_dual_screlu_pat_ext(DualScreluPatExt32& ext) noexcept {
        if constexpr (PatternVer == 3) {
            static constexpr int kRank = DualScreluPatExt32::kRank;
            const auto& canon8 = ds_ext_canon8_tables();
            uint32_t cnt[kFmStatesPerType]{};
            int32_t  sum[kFmStatesPerType]{};
            for (int et = 0; et < kDsExtNumTypes; ++et) {
                std::fill(cnt, cnt + kFmStatesPerType, 0u);
                for (int s = 0; s < kFmStatesPerType; ++s) {
                    ++cnt[canon8[static_cast<size_t>(et)][static_cast<size_t>(s)]];
                }
                for (int f = 0; f < kRank; ++f) {
                    std::fill(sum, sum + kFmStatesPerType, 0);
                    for (int s = 0; s < kFmStatesPerType; ++s) {
                        const uint16_t c = canon8[static_cast<size_t>(et)][static_cast<size_t>(s)];
                        sum[c] += ext.v_pat_ext[et][s][f];
                    }
                    for (int s = 0; s < kFmStatesPerType; ++s) {
                        const uint16_t c = canon8[static_cast<size_t>(et)][static_cast<size_t>(s)];
                        const long avg = std::lround(static_cast<double>(sum[c]) / static_cast<double>(cnt[c]));
                        ext.v_pat_ext[et][s][f] = static_cast<int8_t>(std::clamp<long>(avg, -127L, 127L));
                    }
                }
            }
        } else {
            (void)ext;
        }
    }

    static constexpr int orbit_heat(int sq) noexcept {
        const int r0 = sq >> 3, c0 = sq & 7;
        const int r = (r0 < 4) ? r0 : (7 - r0);
        const int c = (c0 < 4) ? c0 : (7 - c0);
        const int a = (r < c) ? r : c;
        const int b = (r < c) ? c : r;
        if (a == 3 && b == 3) return 0; // (3,3)
        if (a == 2 && b == 3) return 1; // (2,3)
        if (a == 2 && b == 2) return 2; // (2,2)
        if (a == 1 && b == 3) return 3; // (1,3)
        if (a == 1 && b == 2) return 4; // (1,2)
        if (a == 0 && b == 3) return 5; // (0,3)
        if (a == 1 && b == 1) return 6; // (1,1)
        if (a == 0 && b == 2) return 7; // (0,2)
        if (a == 0 && b == 1) return 8; // (0,1)
        return 9;                       // (0,0)
    }

    struct RuntimeV3Data {
        PatternTables                 tbl{};
        HugePageBuffer<StageTable>    stages;
        HugePageBuffer<VarStageTable> var_stages;
        HugePageBuffer<DualScreluTable32> ds32;
    };

    struct WeightsDef {
        HugePageBuffer<StageTable> stages;
        HugePageBuffer<VarStageTable> var_stages;
        HugePageBuffer<FoldedFmTable> fm_table;
        HugePageBuffer<FoldedFmTable8> fm_table8;
        HugePageBuffer<FoldedFmV2Head> fm_v2_head;
        HugePageBuffer<FoldedFmV2Head8> fm_v2_head8;
        HugePageBuffer<DualScreluTable> ds_table;
        HugePageBuffer<DualScreluTable32> ds_table32;
        HugePageBuffer<DualScreluL2Head> ds_l2_head;
        HugePageBuffer<DualScreluPatExt32> ds_pat_ext32;
        struct CopyableAtomicU8 {
            std::atomic<uint8_t> val{0u};
            CopyableAtomicU8() noexcept = default;
            CopyableAtomicU8(const CopyableAtomicU8& o) noexcept
                : val(o.val.load(std::memory_order_relaxed)) {}
            CopyableAtomicU8& operator=(const CopyableAtomicU8& o) noexcept {
                val.store(o.val.load(std::memory_order_relaxed), std::memory_order_relaxed);
                return *this;
            }
            CopyableAtomicU8(CopyableAtomicU8&& o) noexcept
                : val(o.val.load(std::memory_order_relaxed)) {}
            CopyableAtomicU8& operator=(CopyableAtomicU8&& o) noexcept {
                val.store(o.val.load(std::memory_order_relaxed), std::memory_order_relaxed);
                return *this;
            }
        };
        mutable HugePageBuffer<CanonStageTableV3> canon_stages;
        mutable CopyableAtomicU8 canon_pending_{};
        mutable std::shared_ptr<const RuntimeV3Data> rt_v3_cache_;

        std::shared_ptr<const RuntimeV3Data> ensure_runtime_v3() const {
#if defined(__ARM_NEON) || defined(__aarch64__)
            if constexpr (PatternVer != 3) {
                return nullptr;
            } else {
                static std::mutex rt_mu;
                std::lock_guard<std::mutex> lk(rt_mu);
                if (rt_v3_cache_) return rt_v3_cache_;
                if (!has_dual_screlu32() || ds_pat_ext_ptr() != nullptr ||
                    ds_l2_ptr() != nullptr || ds_table32[0].use_exact_mob != 0u) {
                    return nullptr;
                }
                const PatternTables& orig_tbl = kTables;
                auto rt = std::make_shared<RuntimeV3Data>();
                rt->tbl = orig_tbl;
                rt->tbl.sq_count.fill(0u);
                rt->tbl.sq_updates = {};
                rt->tbl.delta_pow3 = {};
                rt->tbl.delta_pow3_x2 = {};

                // Build per-type D4-symmetric center-first digit permutation: perm[tid][new_d] = orig_i
                uint8_t perm[kNumTypes][10]{};
                uint8_t pi8[5][8]{};
                for (int tid = 0; tid < kNumTypes; ++tid) {
                    const auto& ps = orig_tbl.pats[static_cast<size_t>([&]() {
                        for (int p = 0; p < kNumPatterns; ++p)
                            if (orig_tbl.pats[static_cast<size_t>(p)].type_id == tid) return p;
                        return 0;
                    }())];
                    const int k = ps.num_cells;
                    auto sort_range = [&](uint8_t* dst, int start, int len) {
                        for (int i = 0; i < len; ++i) dst[i] = static_cast<uint8_t>(start + i);
                        std::stable_sort(dst, dst + len, [&](uint8_t a, uint8_t b) {
                            const int ha = orbit_heat(ps.cells[a]);
                            const int hb = orbit_heat(ps.cells[b]);
                            return ha < hb;
                        });
                    };
                    if (tid == 0 || tid == 3) {
                        // Extra 2 cells at low digits {0,1}; 8 ds32 cells at high digits {2..9} -> exact /9 via *58255>>19
                        sort_range(perm[tid], 8, 2);
                        sort_range(perm[tid] + 2, 0, 8);
                        const int ft = (tid == 0) ? 0 : 1;
                        for (int j = 0; j < 8; ++j) pi8[ft][j] = perm[tid][2 + j];
                    } else if (tid == 7 || tid == 10 || tid == 11) {
                        // 8 ds32 cells at low digits {0..7}; extra 2 cells (if any) at high digits {8,9} -> %6561
                        sort_range(perm[tid], 0, 8);
                        if (k == 10) sort_range(perm[tid] + 8, 8, 2);
                        const int ft = (tid == 7) ? 2 : ((tid == 10) ? 3 : 4);
                        for (int j = 0; j < 8; ++j) pi8[ft][j] = perm[tid][j];
                    } else {
                        sort_range(perm[tid], 0, k);
                    }
                }

                uint32_t pow3_arr[11];
                pow3_arr[0] = 1u;
                for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;

                // Rebuild rt->tbl delta/update tables with permuted cell weights
                for (int p = 0; p < kNumPatterns; ++p) {
                    const auto& ps = orig_tbl.pats[static_cast<size_t>(p)];
                    const int tid = ps.type_id;
                    const int k = ps.num_cells;
                    uint16_t cell_w[10]{};
                    for (int new_d = 0; new_d < k; ++new_d) {
                        cell_w[perm[tid][new_d]] = static_cast<uint16_t>(pow3_arr[new_d]);
                    }
                    for (int i = 0; i < k; ++i) {
                        const uint8_t sq = ps.cells[i];
                        const uint8_t cidx = rt->tbl.sq_count[sq]++;
                        rt->tbl.sq_updates[sq][cidx] = SqPatUpdate{cell_w[i], static_cast<uint8_t>(p)};
                        rt->tbl.delta_pow3[sq][static_cast<size_t>(p)] = cell_w[i];
                        rt->tbl.delta_pow3_x2[sq][static_cast<size_t>(p)] = static_cast<uint16_t>(cell_w[i] << 1);
                    }
                }

                // Precompute s_orig -> s_rt map per type
                std::vector<uint16_t> map_rt[kNumTypes];
                for (int tid = 0; tid < kNumTypes; ++tid) {
                    const auto& ti = orig_tbl.types[static_cast<size_t>(tid)];
                    const int k = ti.num_cells;
                    const uint32_t sc = ti.state_count;
                    map_rt[tid].resize(sc);
                    uint8_t d[10]{};
                    for (uint32_t s = 0; s < sc; ++s) {
                        uint32_t tmp = s;
                        for (int i = 0; i < k; ++i) { d[i] = static_cast<uint8_t>(tmp % 3u); tmp /= 3u; }
                        uint32_t ns = 0u;
                        for (int new_d = 0; new_d < k; ++new_d) ns += static_cast<uint32_t>(d[perm[tid][new_d]]) * pow3_arr[new_d];
                        map_rt[tid][s] = static_cast<uint16_t>(ns);
                    }
                }

                // Permute StageTableV3 & VarStageTable
                const int n_st = num_stages();
                rt->stages.assign(static_cast<size_t>(n_st), StageTable{});
                rt->var_stages.assign(static_cast<size_t>(n_st), VarStageTable{});
                for (int st = 0; st < n_st; ++st) {
                    const auto& src = stages[static_cast<size_t>(st)];
                    auto& dst = rt->stages[static_cast<size_t>(st)];
                    dst.linear_bias   = src.linear_bias;
                    dst.stage_shift_a = src.stage_shift_a;
                    dst.stage_shift_b = src.stage_shift_b;
                    dst.stage_shift_c = src.stage_shift_c;
                    dst.qb_enabled    = src.qb_enabled;
                    std::memcpy(dst.surplus, src.surplus, sizeof(dst.surplus));
                    std::memcpy(dst.parity_lut, src.parity_lut, sizeof(dst.parity_lut));
                    std::memcpy(dst.potmob_diff, src.potmob_diff, sizeof(dst.potmob_diff));
                    std::memcpy(dst.edge_stab_diff, src.edge_stab_diff, sizeof(dst.edge_stab_diff));
                    std::memcpy(dst.qb_w, src.qb_w, sizeof(dst.qb_w));
                    const uint8_t* sv = var_stages[static_cast<size_t>(st)].var;
                    uint8_t* dv = rt->var_stages[static_cast<size_t>(st)].var;
                    for (int tid = 0; tid < kNumTypes; ++tid) {
                        const auto& ti = orig_tbl.types[static_cast<size_t>(tid)];
                        const uint32_t sc = ti.state_count;
                        const auto& mp = map_rt[tid];
                        if (v3_is_i16_type(tid)) {
                            const int16_t* sw = src.w_i16 + kV3I16Off[static_cast<size_t>(tid)];
                            int16_t* dw = dst.w_i16 + kV3I16Off[static_cast<size_t>(tid)];
                            for (uint32_t s = 0; s < sc; ++s) dw[mp[s]] = sw[s];
                        } else {
                            const int8_t* sw = src.w_i8 + kV3I8Off[static_cast<size_t>(tid)];
                            int8_t* dw = dst.w_i8 + kV3I8Off[static_cast<size_t>(tid)];
                            for (uint32_t s = 0; s < sc; ++s) dw[mp[s]] = sw[s];
                        }
                        if (ti.has_var) {
                            const uint8_t* svt = sv + ti.var_offset;
                            uint8_t* dvt = dv + ti.var_offset;
                            for (uint32_t s = 0; s < sc; ++s) dvt[mp[s]] = svt[s];
                        }
                    }
                }

                // Permute DualScreluTable32 v_pat[0..4]
                rt->ds32.assign(1u, DualScreluTable32{});
                std::memcpy(&rt->ds32[0], &ds_table32[0], sizeof(DualScreluTable32));
                for (int ft = 0; ft < kFmNumTypes; ++ft) {
                    uint8_t d[8]{};
                    for (uint32_t s = 0; s < static_cast<uint32_t>(kFmStatesPerType); ++s) {
                        uint32_t tmp = s;
                        for (int i = 0; i < 8; ++i) { d[i] = static_cast<uint8_t>(tmp % 3u); tmp /= 3u; }
                        uint32_t ns = 0u;
                        for (int j = 0; j < 8; ++j) ns += static_cast<uint32_t>(d[pi8[ft][j]]) * pow3_arr[j];
                        std::memcpy(rt->ds32[0].v_pat[ft][ns], ds_table32[0].v_pat[ft][s], 32u);
                    }
                }
                rt_v3_cache_ = rt;
                return rt_v3_cache_;
            }
#else
            return nullptr;
#endif
        }

        explicit WeightsDef(int n_stages = kDefaultStages) {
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
            return PatternVer >= 3 && !fm_table.empty() && fm_table[0].enabled != 0u;
        }

        bool has_dual_screlu16() const noexcept {
            return PatternVer >= 3 && !ds_table.empty() && ds_table[0].enabled != 0u;
        }

        bool has_dual_screlu32() const noexcept {
            return PatternVer >= 3 && !ds_table32.empty() && ds_table32[0].enabled != 0u;
        }

        bool has_dual_screlu() const noexcept {
            return has_dual_screlu16() || has_dual_screlu32();
        }

        bool has_dual_screlu_l2() const noexcept {
            return has_dual_screlu32() && !ds_l2_head.empty() && ds_l2_head[0].enabled != 0u;
        }

        bool has_dual_screlu_pat8() const noexcept {
            return PatternVer == 3 && has_dual_screlu32() && !ds_pat_ext32.empty() && ds_pat_ext32[0].enabled != 0u;
        }

        const DualScreluL2Head* ds_l2_ptr() const noexcept {
            return has_dual_screlu_l2() ? ds_l2_head.data() : nullptr;
        }

        const DualScreluPatExt32* ds_pat_ext_ptr() const noexcept {
            return has_dual_screlu_pat8() ? ds_pat_ext32.data() : nullptr;
        }

        bool has_canon_v3() const noexcept {
            if constexpr (PatternVer != 3) return false;
            if (canon_pending_.val.load(std::memory_order_acquire) != 0u) {
                static std::mutex canon_mu;
                std::lock_guard<std::mutex> lk(canon_mu);
                if (canon_pending_.val.load(std::memory_order_relaxed) != 0u) {
                    try {
                        (void)build_canon_v3_impl();
                    } catch (...) {
                        canon_stages.clear();
                    }
                    canon_pending_.val.store(0u, std::memory_order_release);
                }
            }
            return canon_stages.size() == stages.size() && !canon_stages.empty();
        }

        bool build_canon_v3() {
            canon_pending_.val.store(0u, std::memory_order_release);
            return build_canon_v3_impl();
        }

        bool build_canon_v3_impl() const {
            if constexpr (PatternVer != 3) {
                canon_stages.clear();
                return false;
            } else {
                const int n_stages = num_stages();
                if (n_stages <= 0) {
                    canon_stages.clear();
                    return false;
                }
                // Reflection swap pairs & canonical class per 10-cell int8 type
                // cls: 1=LR5, 2=F4LR3, 3=F2LR4, 0=RAW(T4)
                static constexpr int kTypeCls[16] = {
                    1, 1, 2, 2, 0, 3, 2, 1, 1, 1, 1, -1, -1, -1, 1, 1
                };
                struct CanonPair {
                    uint16_t s;
                    uint16_t r;
                    uint16_t cidx;
                };
                struct CanonSelf {
                    uint16_t s;
                    uint16_t cidx;
                };
                struct CanonMapPairs {
                    std::vector<CanonPair> pairs;
                    std::vector<CanonSelf> selfs;
                };
                struct CanonV3Tables {
                    CanonMapPairs m_lr5;
                    CanonMapPairs m_t15;
                    CanonMapPairs m_t2;
                    CanonMapPairs m_t3;
                    CanonMapPairs m_t6;
                    CanonMapPairs m_t5;
                };
                static const CanonV3Tables ct = []() {
                    static constexpr uint32_t kPow3[11] = {
                        1u, 3u, 9u, 27u, 81u, 243u, 729u, 2187u, 6561u, 19683u, 59049u
                    };
                    static constexpr int kLr5L[5]    = {0, 1, 2, 3, 8};
                    static constexpr int kLr5R[5]    = {7, 6, 5, 4, 9};
                    static constexpr int kT15L[5]    = {0, 1, 4, 5, 6};
                    static constexpr int kT15R[5]    = {3, 2, 9, 8, 7};
                    static constexpr int kT2F[4]     = {0, 1, 2, 3};
                    static constexpr int kT2L[3]     = {4, 6, 8};
                    static constexpr int kT2R[3]     = {5, 7, 9};
                    static constexpr int kT3F[4]     = {0, 4, 8, 9};
                    static constexpr int kT3L[3]     = {1, 2, 5};
                    static constexpr int kT3R[3]     = {3, 6, 7};
                    static constexpr int kT6F[4]     = {0, 1, 5, 9};
                    static constexpr int kT6L[3]     = {2, 3, 6};
                    static constexpr int kT6R[3]     = {4, 7, 8};
                    static constexpr int kT5F[2]     = {0, 5};
                    static constexpr int kT5L[4]     = {1, 2, 3, 6};
                    static constexpr int kT5R[4]     = {4, 7, 9, 8};
                    auto build_lr5_map = [](const int Lp[5], const int Rp[5]) -> CanonMapPairs {
                        CanonMapPairs mc;
                        mc.pairs.reserve(29450u);
                        mc.selfs.reserve(256u);
                        uint8_t d[10];
                        for (uint32_t s = 0; s < 59049u; ++s) {
                            uint32_t tmp = s;
                            for (int i = 0; i < 10; ++i) { d[i] = static_cast<uint8_t>(tmp % 3u); tmp /= 3u; }
                            uint8_t rd[10];
                            for (int j = 0; j < 5; ++j) {
                                rd[Lp[j]] = d[Rp[j]];
                                rd[Rp[j]] = d[Lp[j]];
                            }
                            uint32_t rs = 0u;
                            for (int i = 0; i < 10; ++i) rs += static_cast<uint32_t>(rd[i]) * kPow3[i];
                            if (s > rs) continue;
                            uint32_t L = 0u, R = 0u;
                            for (int j = 0; j < 5; ++j) {
                                L += static_cast<uint32_t>(d[Lp[j]]) * kPow3[j];
                                R += static_cast<uint32_t>(d[Rp[j]]) * kPow3[j];
                            }
                            const uint16_t cidx = static_cast<uint16_t>(canon_lr5(static_cast<uint16_t>((R << 8) | L)));
                            if (s == rs) mc.selfs.push_back({static_cast<uint16_t>(s), cidx});
                            else         mc.pairs.push_back({static_cast<uint16_t>(s), static_cast<uint16_t>(rs), cidx});
                        }
                        return mc;
                    };
                    auto build_f4lr3_map = [](const int Fp[4], const int Lp[3], const int Rp[3]) -> CanonMapPairs {
                        CanonMapPairs mc;
                        mc.pairs.reserve(28600u);
                        mc.selfs.reserve(2200u);
                        uint8_t d[10];
                        for (uint32_t s = 0; s < 59049u; ++s) {
                            uint32_t tmp = s;
                            for (int i = 0; i < 10; ++i) { d[i] = static_cast<uint8_t>(tmp % 3u); tmp /= 3u; }
                            uint8_t rd[10];
                            for (int j = 0; j < 4; ++j) rd[Fp[j]] = d[Fp[j]];
                            for (int j = 0; j < 3; ++j) {
                                rd[Lp[j]] = d[Rp[j]];
                                rd[Rp[j]] = d[Lp[j]];
                            }
                            uint32_t rs = 0u;
                            for (int i = 0; i < 10; ++i) rs += static_cast<uint32_t>(rd[i]) * kPow3[i];
                            if (s > rs) continue;
                            uint32_t F = 0u, L = 0u, R = 0u;
                            for (int j = 0; j < 4; ++j) F += static_cast<uint32_t>(d[Fp[j]]) * kPow3[j];
                            for (int j = 0; j < 3; ++j) {
                                L += static_cast<uint32_t>(d[Lp[j]]) * kPow3[j];
                                R += static_cast<uint32_t>(d[Rp[j]]) * kPow3[j];
                            }
                            const uint16_t cidx = static_cast<uint16_t>(canon_f4lr3(static_cast<uint16_t>(F + L * 81u + R * 2187u)));
                            if (s == rs) mc.selfs.push_back({static_cast<uint16_t>(s), cidx});
                            else         mc.pairs.push_back({static_cast<uint16_t>(s), static_cast<uint16_t>(rs), cidx});
                        }
                        return mc;
                    };
                    auto build_f2lr4_map = [](const int Fp[2], const int Lp[4], const int Rp[4]) -> CanonMapPairs {
                        CanonMapPairs mc;
                        mc.pairs.reserve(29200u);
                        mc.selfs.reserve(800u);
                        uint8_t d[10];
                        for (uint32_t s = 0; s < 59049u; ++s) {
                            uint32_t tmp = s;
                            for (int i = 0; i < 10; ++i) { d[i] = static_cast<uint8_t>(tmp % 3u); tmp /= 3u; }
                            uint8_t rd[10];
                            for (int j = 0; j < 2; ++j) rd[Fp[j]] = d[Fp[j]];
                            for (int j = 0; j < 4; ++j) {
                                rd[Lp[j]] = d[Rp[j]];
                                rd[Rp[j]] = d[Lp[j]];
                            }
                            uint32_t rs = 0u;
                            for (int i = 0; i < 10; ++i) rs += static_cast<uint32_t>(rd[i]) * kPow3[i];
                            if (s > rs) continue;
                            uint32_t F = 0u, L = 0u, R = 0u;
                            for (int j = 0; j < 2; ++j) F += static_cast<uint32_t>(d[Fp[j]]) * kPow3[j];
                            for (int j = 0; j < 4; ++j) {
                                L += static_cast<uint32_t>(d[Lp[j]]) * kPow3[j];
                                R += static_cast<uint32_t>(d[Rp[j]]) * kPow3[j];
                            }
                            const uint16_t cidx = static_cast<uint16_t>(canon_f2lr4(static_cast<uint16_t>(F + L * 9u + R * 729u)));
                            if (s == rs) mc.selfs.push_back({static_cast<uint16_t>(s), cidx});
                            else         mc.pairs.push_back({static_cast<uint16_t>(s), static_cast<uint16_t>(rs), cidx});
                        }
                        return mc;
                    };
                    return CanonV3Tables{
                        build_lr5_map(kLr5L, kLr5R),
                        build_lr5_map(kT15L, kT15R),
                        build_f4lr3_map(kT2F, kT2L, kT2R),
                        build_f4lr3_map(kT3F, kT3L, kT3R),
                        build_f4lr3_map(kT6F, kT6L, kT6R),
                        build_f2lr4_map(kT5F, kT5L, kT5R)
                    };
                }();

                HugePageBuffer<CanonStageTableV3> tmp;
                tmp.assign(static_cast<size_t>(n_stages), CanonStageTableV3{});
                for (int st = 0; st < n_stages; ++st) {
                    const auto& src_t = stages[static_cast<size_t>(st)];
                    auto& dst_t       = tmp[static_cast<size_t>(st)];
                    std::memcpy(dst_t.w_i16, src_t.w_i16, sizeof(dst_t.w_i16));
                    std::memcpy(dst_t.surplus, src_t.surplus, sizeof(dst_t.surplus));
                    std::memcpy(dst_t.parity_lut, src_t.parity_lut, sizeof(dst_t.parity_lut));
                    std::memcpy(dst_t.potmob_diff, src_t.potmob_diff, sizeof(dst_t.potmob_diff));
                    std::memcpy(dst_t.edge_stab_diff, src_t.edge_stab_diff, sizeof(dst_t.edge_stab_diff));
                    dst_t.linear_bias   = src_t.linear_bias;
                    dst_t.stage_shift_a = src_t.stage_shift_a;
                    dst_t.stage_shift_b = src_t.stage_shift_b;
                    dst_t.stage_shift_c = src_t.stage_shift_c;

                    for (int tid = 0; tid < 16; ++tid) {
                        const int cls = kTypeCls[tid];
                        if (cls < 0) continue;
                        const int8_t* sw = src_t.w_i8 + kV3I8Off[static_cast<size_t>(tid)];
                        int8_t* dw       = dst_t.w_i8 + kV3CanonI8Off[static_cast<size_t>(tid)];
                        if (cls == 0) {
                            std::memcpy(dw, sw, 59049u);
                            continue;
                        }
                        const CanonMapPairs* mc = nullptr;
                        if (tid == 15)     mc = &ct.m_t15;
                        else if (cls == 1) mc = &ct.m_lr5;
                        else if (tid == 2) mc = &ct.m_t2;
                        else if (tid == 3) mc = &ct.m_t3;
                        else if (tid == 6) mc = &ct.m_t6;
                        else               mc = &ct.m_t5;
                        for (const auto& pr : mc->pairs) {
                            const int8_t v = sw[pr.s];
                            if (__builtin_expect(v != sw[pr.r], 0)) {
                                canon_stages.clear();
                                return false;
                            }
                            dw[pr.cidx] = v;
                        }
                        for (const auto& sf : mc->selfs) {
                            dw[sf.cidx] = sw[sf.s];
                        }
                    }
                }
                canon_stages = std::move(tmp);
                return true;
            }
        }

        bool has_folded_fm8() const noexcept {
            return PatternVer >= 3 && !fm_table8.empty() && fm_table8[0].enabled != 0u;
        }

        bool has_folded_fm() const noexcept {
            return has_folded_fm16() || has_folded_fm8();
        }

        int fm_rank() const noexcept {
            return has_folded_fm8() ? 8 : (has_folded_fm16() ? 16 : 0);
        }

        bool has_folded_fm16_v2() const noexcept {
            return has_folded_fm16() && !fm_v2_head.empty() && fm_v2_head[0].enabled != 0u;
        }

        bool has_folded_fm8_v2() const noexcept {
            return has_folded_fm8() && !fm_v2_head8.empty() && fm_v2_head8[0].enabled != 0u;
        }

        bool has_folded_fm_v2() const noexcept {
            return has_folded_fm16_v2() || has_folded_fm8_v2();
        }

        const FoldedFmV2Head* fm_v2_ptr16() const noexcept {
            return has_folded_fm16_v2() ? fm_v2_head.data() : nullptr;
        }

        const FoldedFmV2Head8* fm_v2_ptr8() const noexcept {
            return has_folded_fm8_v2() ? fm_v2_head8.data() : nullptr;
        }

        size_t memory_bytes() const noexcept {
            if constexpr (PatternVer >= 2) {
                return stages.size() * sizeof(StageTable)
                     + var_stages.size() * sizeof(VarStageTable)
                     + fm_table.size() * sizeof(FoldedFmTable)
                     + fm_table8.size() * sizeof(FoldedFmTable8)
                     + fm_v2_head.size() * sizeof(FoldedFmV2Head)
                     + fm_v2_head8.size() * sizeof(FoldedFmV2Head8)
                     + ds_table.size() * sizeof(DualScreluTable)
                     + ds_table32.size() * sizeof(DualScreluTable32)
                     + ds_l2_head.size() * sizeof(DualScreluL2Head)
                     + ds_pat_ext32.size() * sizeof(DualScreluPatExt32);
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
                    if constexpr (PatternVer >= 3) {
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
            if constexpr (PatternVer >= 3) {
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
                if (!ds_table.empty()) {
                    symmetrize_dual_screlu(ds_table[0]);
                }
                if (!ds_table32.empty()) {
                    symmetrize_dual_screlu(ds_table32[0]);
                }
                if (!ds_pat_ext32.empty()) {
                    symmetrize_dual_screlu_pat_ext(ds_pat_ext32[0]);
                }
                if constexpr (PatternVer == 3) {
                    canon_stages.clear();
                    canon_pending_.val.store(1u, std::memory_order_release);
                    rt_v3_cache_.reset();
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
            const bool save_ds32    = has_dual_screlu32();
            const bool save_ds_pat8 = save_ds32 && has_dual_screlu_pat8();
            const bool save_ds_l2   = save_ds32 && has_dual_screlu_l2();
            const bool save_ds16    = !save_ds32 && has_dual_screlu16();
            const bool save_ds      = save_ds32 || save_ds16;
            const bool save_fm16    = !save_ds && has_folded_fm16();
            const bool save_fm8     = !save_ds && !save_fm16 && has_folded_fm8();
            const bool save_fm16_v2 = save_fm16 && has_folded_fm16_v2();
            const bool save_fm8_v2  = save_fm8 && has_folded_fm8_v2();
            if constexpr (PatternVer >= 3) {
                if (save_ds32) {
                    payload += sizeof(DualScreluTable32);
                    csum = p2core_fnv1a64_update(csum, ds_table32.data(), sizeof(DualScreluTable32));
                    if (save_ds_pat8) {
                        payload += sizeof(DualScreluPatExt32);
                        csum = p2core_fnv1a64_update(csum, ds_pat_ext32.data(), sizeof(DualScreluPatExt32));
                    }
                    if (save_ds_l2) {
                        payload += sizeof(DualScreluL2Head);
                        csum = p2core_fnv1a64_update(csum, ds_l2_head.data(), sizeof(DualScreluL2Head));
                    }
                } else if (save_ds16) {
                    payload += sizeof(DualScreluTable);
                    csum = p2core_fnv1a64_update(csum, ds_table.data(), sizeof(DualScreluTable));
                } else if (save_fm16) {
                    payload += sizeof(FoldedFmTable);
                    csum = p2core_fnv1a64_update(csum, fm_table.data(), sizeof(FoldedFmTable));
                    if (save_fm16_v2) {
                        payload += sizeof(FoldedFmV2Head);
                        csum = p2core_fnv1a64_update(csum, fm_v2_head.data(), sizeof(FoldedFmV2Head));
                    }
                } else if (save_fm8) {
                    payload += sizeof(FoldedFmTable8);
                    csum = p2core_fnv1a64_update(csum, fm_table8.data(), sizeof(FoldedFmTable8));
                    if (save_fm8_v2) {
                        payload += sizeof(FoldedFmV2Head8);
                        csum = p2core_fnv1a64_update(csum, fm_v2_head8.data(), sizeof(FoldedFmV2Head8));
                    }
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
            if constexpr (PatternVer >= 3) {
                hdr.reserved[0] |= kV3FlagStageShifts;
                if (save_ds32) {
                    hdr.reserved[0] |= kV3FlagDualScrelu32;
                    if (save_ds_pat8) hdr.reserved[0] |= kV3FlagDualScreluPat8;
                    if (save_ds_l2)   hdr.reserved[0] |= kV3FlagDualScreluL2;
                } else if (save_ds16) hdr.reserved[0] |= kV3FlagDualScrelu;
                else if (save_fm16) hdr.reserved[0] |= kV3FlagFoldedFm;
                else if (save_fm8)  hdr.reserved[0] |= kV3FlagFoldedFm8;
                if (save_fm16_v2 || save_fm8_v2) hdr.reserved[0] |= kV3FlagFoldedFmV2;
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
            if constexpr (PatternVer >= 3) {
                if (save_ds32) {
                    ok = ok && (std::fwrite(ds_table32.data(), sizeof(DualScreluTable32), 1, fp.get()) == 1);
                    if (save_ds_pat8) {
                        ok = ok && (std::fwrite(ds_pat_ext32.data(), sizeof(DualScreluPatExt32), 1, fp.get()) == 1);
                    }
                    if (save_ds_l2) {
                        ok = ok && (std::fwrite(ds_l2_head.data(), sizeof(DualScreluL2Head), 1, fp.get()) == 1);
                    }
                } else if (save_ds16) {
                    ok = ok && (std::fwrite(ds_table.data(), sizeof(DualScreluTable), 1, fp.get()) == 1);
                } else if (save_fm16) {
                    ok = ok && (std::fwrite(fm_table.data(), sizeof(FoldedFmTable), 1, fp.get()) == 1);
                    if (save_fm16_v2) {
                        ok = ok && (std::fwrite(fm_v2_head.data(), sizeof(FoldedFmV2Head), 1, fp.get()) == 1);
                    }
                } else if (save_fm8) {
                    ok = ok && (std::fwrite(fm_table8.data(), sizeof(FoldedFmTable8), 1, fp.get()) == 1);
                    if (save_fm8_v2) {
                        ok = ok && (std::fwrite(fm_v2_head8.data(), sizeof(FoldedFmV2Head8), 1, fp.get()) == 1);
                    }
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
            (void)std::setvbuf(fp.get(), nullptr, _IOFBF, 262144);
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
            const bool has_fm16  = (PatternVer >= 3) && ((hdr.reserved[0] & kV3FlagFoldedFm) != 0u);
            const bool has_fm8   = (PatternVer >= 3) && ((hdr.reserved[0] & kV3FlagFoldedFm8) != 0u);
            const bool has_fm_v2 = (PatternVer >= 3) && ((hdr.reserved[0] & kV3FlagFoldedFmV2) != 0u);
            const bool has_ds      = (PatternVer >= 3) && ((hdr.reserved[0] & kV3FlagDualScrelu) != 0u);
            const bool has_ds32    = (PatternVer >= 3) && ((hdr.reserved[0] & kV3FlagDualScrelu32) != 0u);
            const bool has_ds_l2   = (PatternVer >= 3) && ((hdr.reserved[0] & kV3FlagDualScreluL2) != 0u);
            const bool has_ds_pat8 = (PatternVer >= 3) && ((hdr.reserved[0] & kV3FlagDualScreluPat8) != 0u);
            if (has_fm16 && has_fm8) return false;
            if (has_fm_v2 && !has_fm16 && !has_fm8) return false;
            if ((has_ds && has_ds32) || ((has_ds || has_ds32) && (has_fm16 || has_fm8 || has_fm_v2))) return false;
            if ((has_ds_l2 || has_ds_pat8) && !has_ds32) return false;
            if (has_ds_pat8 && PatternVer != 3) return false;
            const uint64_t stages_bytes = static_cast<uint64_t>(hdr.num_stages) * sizeof(StageTable);
            uint64_t expected_payload = stages_bytes;
            if constexpr (PatternVer >= 2) {
                expected_payload += static_cast<uint64_t>(hdr.num_stages) * sizeof(VarStageTable);
            }
            if constexpr (PatternVer >= 3) {
                if (has_ds32) {
                    expected_payload += sizeof(DualScreluTable32);
                    if (has_ds_pat8) expected_payload += sizeof(DualScreluPatExt32);
                    if (has_ds_l2)   expected_payload += sizeof(DualScreluL2Head);
                } else if (has_ds) {
                    expected_payload += sizeof(DualScreluTable);
                } else if (has_fm16) {
                    expected_payload += sizeof(FoldedFmTable);
                    if (has_fm_v2) expected_payload += sizeof(FoldedFmV2Head);
                } else if (has_fm8) {
                    expected_payload += sizeof(FoldedFmTable8);
                    if (has_fm_v2) expected_payload += sizeof(FoldedFmV2Head8);
                }
            }
            if (hdr.payload_bytes != expected_payload) {
                return false;
            }
            auto read_and_hash = [&](void* dst, size_t bytes, uint64_t& h) noexcept -> bool {
                auto* out = static_cast<uint8_t*>(dst);
                size_t rem = bytes;
                while (rem > 0u) {
                    const size_t chunk = (rem > 262144u) ? 262144u : rem;
                    if (std::fread(out, 1, chunk, fp.get()) != chunk) return false;
                    h = p2core_fnv1a64_update(h, out, chunk);
                    out += chunk;
                    rem -= chunk;
                }
                return true;
            };
            HugePageBuffer<StageTable> tmp(static_cast<size_t>(hdr.num_stages));
            uint64_t csum = 0xCBF29CE484222325ULL;
            if (!read_and_hash(tmp.data(), static_cast<size_t>(stages_bytes), csum)) {
                return false;
            }
            if constexpr (PatternVer >= 2) {
                HugePageBuffer<VarStageTable> tmp_v(static_cast<size_t>(hdr.num_stages));
                const uint64_t var_bytes = static_cast<uint64_t>(hdr.num_stages) * sizeof(VarStageTable);
                if (!read_and_hash(tmp_v.data(), static_cast<size_t>(var_bytes), csum)) {
                    return false;
                }

                HugePageBuffer<FoldedFmTable> tmp_fm16;
                HugePageBuffer<FoldedFmTable8> tmp_fm8;
                HugePageBuffer<FoldedFmV2Head> tmp_v2_16;
                HugePageBuffer<FoldedFmV2Head8> tmp_v2_8;
                HugePageBuffer<DualScreluTable> tmp_ds;
                HugePageBuffer<DualScreluTable32> tmp_ds32;
                HugePageBuffer<DualScreluPatExt32> tmp_ds_pat_ext;
                HugePageBuffer<DualScreluL2Head> tmp_ds_l2;
                if constexpr (PatternVer >= 3) {
                    if (has_ds32) {
                        tmp_ds32.resize(1);
                        if (std::fread(tmp_ds32.data(), sizeof(DualScreluTable32), 1, fp.get()) != 1) {
                            return false;
                        }
                        csum = p2core_fnv1a64_update(csum, tmp_ds32.data(), sizeof(DualScreluTable32));
                        if (has_ds_pat8) {
                            tmp_ds_pat_ext.resize(1);
                            if (std::fread(tmp_ds_pat_ext.data(), sizeof(DualScreluPatExt32), 1, fp.get()) != 1) {
                                return false;
                            }
                            csum = p2core_fnv1a64_update(csum, tmp_ds_pat_ext.data(), sizeof(DualScreluPatExt32));
                        }
                        if (has_ds_l2) {
                            tmp_ds_l2.resize(1);
                            if (std::fread(tmp_ds_l2.data(), sizeof(DualScreluL2Head), 1, fp.get()) != 1) {
                                return false;
                            }
                            csum = p2core_fnv1a64_update(csum, tmp_ds_l2.data(), sizeof(DualScreluL2Head));
                        }
                    } else if (has_ds) {
                        tmp_ds.resize(1);
                        if (std::fread(tmp_ds.data(), sizeof(DualScreluTable), 1, fp.get()) != 1) {
                            return false;
                        }
                        csum = p2core_fnv1a64_update(csum, tmp_ds.data(), sizeof(DualScreluTable));
                    } else if (has_fm16) {
                        tmp_fm16.resize(1);
                        if (std::fread(tmp_fm16.data(), sizeof(FoldedFmTable), 1, fp.get()) != 1) {
                            return false;
                        }
                        csum = p2core_fnv1a64_update(csum, tmp_fm16.data(), sizeof(FoldedFmTable));
                        if (has_fm_v2) {
                            tmp_v2_16.resize(1);
                            if (std::fread(tmp_v2_16.data(), sizeof(FoldedFmV2Head), 1, fp.get()) != 1) {
                                return false;
                            }
                            csum = p2core_fnv1a64_update(csum, tmp_v2_16.data(), sizeof(FoldedFmV2Head));
                        }
                    } else if (has_fm8) {
                        tmp_fm8.resize(1);
                        if (std::fread(tmp_fm8.data(), sizeof(FoldedFmTable8), 1, fp.get()) != 1) {
                            return false;
                        }
                        csum = p2core_fnv1a64_update(csum, tmp_fm8.data(), sizeof(FoldedFmTable8));
                        if (has_fm_v2) {
                            tmp_v2_8.resize(1);
                            if (std::fread(tmp_v2_8.data(), sizeof(FoldedFmV2Head8), 1, fp.get()) != 1) {
                                return false;
                            }
                            csum = p2core_fnv1a64_update(csum, tmp_v2_8.data(), sizeof(FoldedFmV2Head8));
                        }
                    }
                }
                fp.reset();
                if (csum != hdr.checksum_fnv1a64) return false;
                if constexpr (PatternVer >= 3) {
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
                    auto validate_fm_v2 = [](const auto& v2) noexcept -> bool {
                        for (int st = 0; st < kMaxStages; ++st) {
                            for (int j = 0; j < v2.kHalf; ++j) {
                                if (v2.stages[st].gamma[j] < -4096 || v2.stages[st].gamma[j] > 4096) return false;
                            }
                            for (int f = 0; f < v2.kRank; ++f) {
                                if (v2.stages[st].beta[f] < -4096 || v2.stages[st].beta[f] > 4096) return false;
                            }
                        }
                        return true;
                    };
                    auto validate_ds = [](const auto& ds) noexcept -> bool {
                        using DsT = std::decay_t<decltype(ds)>;
                        if (ds.use_exact_mob > 1u) return false;
                        for (int st = 0; st < kMaxStages; ++st) {
                            const auto& sd = ds.stages[st];
                            for (int f = 0; f < DsT::kRank; ++f) {
                                if (sd.w_pos[f] < -4096 || sd.w_pos[f] > 4096) return false;
                                if (sd.w_neg[f] < -4096 || sd.w_neg[f] > 4096) return false;
                                if (sd.bias[f]  < -1024 || sd.bias[f]  > 1024) return false;
                            }
                            for (int m = 0; m < kMobStates; ++m) {
                                if (sd.lin_mymob[m]  < -32767 || sd.lin_mymob[m]  > 32767) return false;
                                if (sd.lin_oppmob[m] < -32767 || sd.lin_oppmob[m] > 32767) return false;
                            }
                            for (int d = 0; d < kMobDiffStates; ++d) {
                                if (sd.lin_mob_diff[d] < -32767 || sd.lin_mob_diff[d] > 32767) return false;
                            }
                        }
                        return true;
                    };
                    auto validate_ds_l2 = [](const DualScreluL2Head& l2) noexcept -> bool {
                        for (int st = 0; st < kMaxStages; ++st) {
                            const auto& sd2 = l2.stages[st];
                            for (int j = 0; j < kDsL2Dim; ++j) {
                                if (sd2.b1[j] < -1024 || sd2.b1[j] > 1024) return false;
                                if (sd2.w2[j] < -4096 || sd2.w2[j] > 4096) return false;
                            }
                        }
                        return true;
                    };
                    if (has_ds32 && !validate_ds(tmp_ds32[0])) return false;
                    if (has_ds_l2 && !validate_ds_l2(tmp_ds_l2[0])) return false;
                    if (has_ds   && !validate_ds(tmp_ds[0]))   return false;
                    if (has_fm16 && !validate_fm(tmp_fm16[0])) return false;
                    if (has_fm8  && !validate_fm(tmp_fm8[0]))  return false;
                    if (has_fm_v2 && has_fm16 && !validate_fm_v2(tmp_v2_16[0])) return false;
                    if (has_fm_v2 && has_fm8  && !validate_fm_v2(tmp_v2_8[0]))  return false;
                }
                stages     = std::move(tmp);
                var_stages = std::move(tmp_v);
                if (has_ds32) {
                    ds_table32 = std::move(tmp_ds32);
                    if (has_ds_pat8) ds_pat_ext32 = std::move(tmp_ds_pat_ext);
                    else             ds_pat_ext32.clear();
                    if (has_ds_l2)   ds_l2_head = std::move(tmp_ds_l2);
                    else             ds_l2_head.clear();
                    ds_table.clear();
                    fm_table.clear();
                    fm_table8.clear();
                    fm_v2_head.clear();
                    fm_v2_head8.clear();
                } else if (has_ds) {
                    ds_table = std::move(tmp_ds);
                    ds_table32.clear();
                    ds_l2_head.clear();
                    ds_pat_ext32.clear();
                    fm_table.clear();
                    fm_table8.clear();
                    fm_v2_head.clear();
                    fm_v2_head8.clear();
                } else if (has_fm16) {
                    ds_table.clear();
                    ds_table32.clear();
                    ds_l2_head.clear();
                    ds_pat_ext32.clear();
                    fm_table = std::move(tmp_fm16);
                    fm_table8.clear();
                    if (has_fm_v2) {
                        fm_v2_head = std::move(tmp_v2_16);
                        fm_v2_head8.clear();
                    } else {
                        fm_v2_head.clear();
                        fm_v2_head8.clear();
                    }
                } else if (has_fm8) {
                    ds_table.clear();
                    ds_table32.clear();
                    ds_l2_head.clear();
                    ds_pat_ext32.clear();
                    fm_table8 = std::move(tmp_fm8);
                    fm_table.clear();
                    if (has_fm_v2) {
                        fm_v2_head8 = std::move(tmp_v2_8);
                        fm_v2_head.clear();
                    } else {
                        fm_v2_head.clear();
                        fm_v2_head8.clear();
                    }
                } else {
                    ds_table.clear();
                    ds_table32.clear();
                    ds_l2_head.clear();
                    ds_pat_ext32.clear();
                    fm_table.clear();
                    fm_table8.clear();
                    fm_v2_head.clear();
                    fm_v2_head8.clear();
                }
            } else {
                fp.reset();
                if (csum != hdr.checksum_fnv1a64) return false;
                stages = std::move(tmp);
                ds_table.clear();
                ds_table32.clear();
                ds_l2_head.clear();
                ds_pat_ext32.clear();
                fm_table.clear();
                fm_table8.clear();
                fm_v2_head.clear();
                fm_v2_head8.clear();
            }
            if constexpr (PatternVer == 3) {
                canon_stages.clear();
                canon_pending_.val.store(1u, std::memory_order_release);
                rt_v3_cache_.reset();
            }
            return true;
        }
    };

    template <bool IsCanon, typename Self>
    struct WeightsSelector { using type = typename Self::WeightsDef; };
    template <typename Self>
    struct WeightsSelector<true, Self> { using type = typename P2CoreEvalBase<PatternVer, false>::WeightsDef; };
    using Weights = typename WeightsSelector<CanonD4, P2CoreEvalBase>::type;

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

    struct alignas(64) StageMetaV3 {
        int32_t linear_bias = 0;                   //  4 B
        int32_t glob_pad = 0;                      //  4 B
        uint8_t stage_shift_a = 7u;                //  1 B
        uint8_t stage_shift_b = 6u;                //  1 B
        uint8_t stage_shift_c = 6u;                //  1 B
        uint8_t pad0 = 0u;                         //  1 B
        int16_t parity_lut[kParityStates]{};       // 32 B
        int16_t edge_stab_diff[kEdgeStabStates]{}; // 66 B
        int16_t potmob_diff[kPotMobStates]{};      //130 B
        int16_t surplus[kSurplusStates]{};         //130 B
        uint8_t pad1[14]{};                        // -> exact 384 B (6 cache lines)
    };
    static_assert(sizeof(StageMetaV3) == 384, "StageMetaV3 must be 384 bytes");

    explicit P2CoreEvalBase(std::shared_ptr<const Weights> weights = nullptr,
                        bool use_nl_head = true,
                        bool use_sigma   = true)
        : weights_(weights ? std::move(weights) : []() {
              auto w = std::make_shared<Weights>();
              if constexpr (CanonD4) (void)w->build_canon_v3();
              return w;
          }()),
          num_stages_(static_cast<int>(weights_->stages.size())),
          use_nl_head_(use_nl_head),
          use_sigma_(CanonD4 ? false : use_sigma) {
        if constexpr (CanonD4) {
            (void)weights_->has_canon_v3();
        }
        if constexpr (PatternVer >= 3) {
            const int ns = std::min(num_stages_, kMaxStages);
            for (int st = 0; st < ns; ++st) {
                const auto& tab = weights_->stages[static_cast<size_t>(st)];
                int32_t max_par = 0, max_pot = 0, max_est = 0;
                for (int i = 0; i < kParityStates; ++i)
                    max_par = std::max<int32_t>(max_par, std::abs(static_cast<int32_t>(tab.parity_lut[i])));
                for (int i = 0; i < kPotMobStates; ++i)
                    max_pot = std::max<int32_t>(max_pot, std::abs(static_cast<int32_t>(tab.potmob_diff[i])));
                for (int i = 0; i < kEdgeStabStates; ++i)
                    max_est = std::max<int32_t>(max_est, std::abs(static_cast<int32_t>(tab.edge_stab_diff[i])));
                const int32_t gp = (max_par + max_pot + max_est + 7) >> 3;
                stage_max_glob_units_[static_cast<size_t>(st)] = gp;
                if constexpr (PatternVer == 3 && !CanonD4) {
                    StageMetaV3& meta = stage_meta_v3_[static_cast<size_t>(st)];
                    meta.linear_bias   = tab.linear_bias;
                    meta.glob_pad      = gp;
                    meta.stage_shift_a = tab.stage_shift_a;
                    meta.stage_shift_b = tab.stage_shift_b;
                    meta.stage_shift_c = tab.stage_shift_c;
                    for (int i = 0; i < kParityStates; ++i)    meta.parity_lut[i]     = tab.parity_lut[i];
                    for (int i = 0; i < kEdgeStabStates; ++i)  meta.edge_stab_diff[i] = tab.edge_stab_diff[i];
                    for (int i = 0; i < kPotMobStates; ++i)    meta.potmob_diff[i]    = tab.potmob_diff[i];
                    for (int i = 0; i < kSurplusStates; ++i)   meta.surplus[i]        = tab.surplus[i];
                }
            }
        }
        refresh_ds_cache();
        reset(0ULL, 0ULL);
    }

    __attribute__((always_inline)) inline const PatternTables& active_tables() const noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            return *active_tbl_ptr_;
        } else {
            return kTables;
        }
    }

    __attribute__((always_inline)) inline const auto& active_stage(int st_id) const noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            return active_stages_ptr_[static_cast<size_t>(st_id)];
        } else if constexpr (CanonD4) {
            return weights_->canon_stages[static_cast<size_t>(st_id)];
        } else {
            return weights_->stages[static_cast<size_t>(st_id)];
        }
    }

    __attribute__((always_inline)) inline const uint8_t* active_var_ptr(int st_id) const noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            return active_var_stages_ptr_[static_cast<size_t>(st_id)].var;
        } else {
            return weights_->var_ptr(st_id);
        }
    }

    void refresh_ds_cache() noexcept {
        ds32_pure_ptr_ = nullptr;
        ds32_stage_mask_ = 0ULL;
        if constexpr (PatternVer == 3 && !CanonD4) {
            active_tbl_ptr_        = &kTables;
            active_stages_ptr_     = weights_ ? weights_->stages.data() : nullptr;
            active_var_stages_ptr_ = weights_ ? weights_->var_stages.data() : nullptr;
            if (weights_ && weights_->has_dual_screlu32() &&
                !weights_->ds_pat_ext_ptr() && !weights_->ds_l2_ptr() &&
                weights_->ds_table32[0].use_exact_mob == 0u) {
                if (!rt_v3_) rt_v3_ = weights_->ensure_runtime_v3();
                if (rt_v3_) {
                    active_tbl_ptr_        = &rt_v3_->tbl;
                    active_stages_ptr_     = rt_v3_->stages.data();
                    active_var_stages_ptr_ = rt_v3_->var_stages.data();
                }
                if (use_nl_head_) {
                    ds32_pure_ptr_ = rt_v3_ ? &rt_v3_->ds32[0] : &weights_->ds_table32[0];
                    for (int st = 0; st < kMaxStages; ++st) {
                        if (ds32_pure_ptr_->stage_enabled[st] != 0u) {
                            ds32_stage_mask_ |= (1ULL << st);
                        }
                    }
                }
            }
        }
    }

    int32_t stage_max_glob_units(int ply) const noexcept {
        return stage_max_glob_units_[static_cast<size_t>(stage_idx(ply))];
    }

    void set_use_nl_head(bool v) noexcept { use_nl_head_ = v; refresh_ds_cache(); }
    void set_use_sigma(bool v) noexcept   { use_sigma_   = CanonD4 ? false : v; }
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
        int16_t stab_full[256]{};    // low byte = stab_pop8, high signed byte = 2*pop8 - 8
        int16_t stab_full_nc[256]{}; // low byte = stab_pop8_nc, high signed byte = 2*pop8_nc - 6
    };

    static inline const EdgeStabDiffLuts& edge_stab_diff_luts() noexcept {
        static const EdgeStabDiffLuts luts = []() {
            EdgeStabDiffLuts t{};
            for (int m = 0; m < 256; ++m) {
                uint8_t pre = 0u;
                for (int i = 0; i < 8 && ((m >> i) & 1); ++i) pre |= static_cast<uint8_t>(1u << i);
                uint8_t suf = 0u;
                for (int i = 7; i >= 0 && ((m >> i) & 1); --i) suf |= static_cast<uint8_t>(1u << i);
                const int p8        = __builtin_popcount(static_cast<unsigned>(m));
                const int sp        = __builtin_popcount(static_cast<unsigned>(pre | suf));
                const int cbits     = (m & 1) + (m >> 7);
                const int f_full    = (p8 << 1) - 8;
                const int f_full_nc = ((p8 - cbits) << 1) - 6;
                const uint16_t u_full = static_cast<uint16_t>(
                    (static_cast<uint32_t>(static_cast<uint8_t>(f_full)) << 8) | static_cast<uint32_t>(sp));
                const uint16_t u_nc = static_cast<uint16_t>(
                    (static_cast<uint32_t>(static_cast<uint8_t>(f_full_nc)) << 8) | static_cast<uint32_t>(sp - cbits));
                t.stab_full[m]    = static_cast<int16_t>(u_full);
                t.stab_full_nc[m] = static_cast<int16_t>(u_nc);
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
        if constexpr (kZeroLutEdgeStab) {
            uint64x2_t vc0 = vandq_u64(vPO, vdupq_n_u64(0x0101010101010101ULL));
            vc0 = vorrq_u64(vc0, vshrq_n_u64(vc0, 7));
            vc0 = vorrq_u64(vc0, vshrq_n_u64(vc0, 14));
            vc0 = vorrq_u64(vc0, vshrq_n_u64(vc0, 28));

            uint64x2_t vc7 = vandq_u64(vPO, vdupq_n_u64(0x8080808080808080ULL));
            vc7 = vorrq_u64(vc7, vshlq_n_u64(vc7, 7));
            vc7 = vorrq_u64(vc7, vshlq_n_u64(vc7, 14));
            vc7 = vorrq_u64(vc7, vshlq_n_u64(vc7, 28));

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
            // Variant II-GPR: 1 KiB corner-pre-subtracted L1D LUT with pure-GPR col0/col7 pack (zero NEON->GPR umov)
            const auto& luts = edge_stab_diff_luts();
            constexpr uint64_t kCol0Mask = 0x0101010101010101ULL;
            constexpr uint64_t kColMul   = 0x0102040810204080ULL;
            const uint8_t p_top = static_cast<uint8_t>(P);
            const uint8_t p_bot = static_cast<uint8_t>(P >> 56);
            const uint8_t o_top = static_cast<uint8_t>(O);
            const uint8_t o_bot = static_cast<uint8_t>(O >> 56);
            const uint8_t p_lft = static_cast<uint8_t>(((P & kCol0Mask) * kColMul) >> 56);
            const uint8_t o_lft = static_cast<uint8_t>(((O & kCol0Mask) * kColMul) >> 56);
            const uint8_t p_rgt = static_cast<uint8_t>((((P >> 7) & kCol0Mask) * kColMul) >> 56);
            const uint8_t o_rgt = static_cast<uint8_t>((((O >> 7) & kCol0Mask) * kColMul) >> 56);

            auto edge_nc = [&](uint8_t pm, uint8_t om) noexcept -> int {
                const int32_t vp = static_cast<int32_t>(luts.stab_full_nc[pm]);
                const int32_t vo = static_cast<int32_t>(luts.stab_full_nc[om]);
                const int32_t f_d = vp >> 8;
                const int32_t o_d = (vp & 0xFF) - (vo & 0xFF);
                const int32_t mask = -static_cast<int32_t>(static_cast<uint8_t>(pm | om) == 0xFFu);
                return o_d ^ ((o_d ^ f_d) & mask);
            };
            auto edge_c = [&](uint8_t pm, uint8_t om) noexcept -> int {
                const int32_t vp = static_cast<int32_t>(luts.stab_full[pm]);
                const int32_t vo = static_cast<int32_t>(luts.stab_full[om]);
                const int32_t f_d = vp >> 8;
                const int32_t o_d = (vp & 0xFF) - (vo & 0xFF);
                const int32_t mask = -static_cast<int32_t>(static_cast<uint8_t>(pm | om) == 0xFFu);
                return o_d ^ ((o_d ^ f_d) & mask);
            };
            const int d = edge_nc(p_top, o_top)
                        + edge_nc(p_bot, o_bot)
                        + edge_c(p_lft, o_lft)
                        + edge_c(p_rgt, o_rgt);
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

        auto edge_nc = [&](uint8_t pm, uint8_t om) noexcept -> int {
            const int32_t vp = static_cast<int32_t>(luts.stab_full_nc[pm]);
            const int32_t vo = static_cast<int32_t>(luts.stab_full_nc[om]);
            const int32_t f_d = vp >> 8;
            const int32_t o_d = (vp & 0xFF) - (vo & 0xFF);
            const int32_t mask = -static_cast<int32_t>(static_cast<uint8_t>(pm | om) == 0xFFu);
            return o_d ^ ((o_d ^ f_d) & mask);
        };
        auto edge_c = [&](uint8_t pm, uint8_t om) noexcept -> int {
            const int32_t vp = static_cast<int32_t>(luts.stab_full[pm]);
            const int32_t vo = static_cast<int32_t>(luts.stab_full[om]);
            const int32_t f_d = vp >> 8;
            const int32_t o_d = (vp & 0xFF) - (vo & 0xFF);
            const int32_t mask = -static_cast<int32_t>(static_cast<uint8_t>(pm | om) == 0xFFu);
            return o_d ^ ((o_d ^ f_d) & mask);
        };
        const int d = edge_nc(p_top, o_top)
                    + edge_nc(p_bot, o_bot)
                    + edge_c(p_lft, o_lft)
                    + edge_c(p_rgt, o_rgt);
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

    template <typename FmTable, typename V2Head>
    static inline int32_t eval_folded_fm_q3_from_eff(const FmTable& fm,
                                                      int st,
                                                      const uint16_t eff[kNumPatterns],
                                                      uint8_t disc_p,
                                                      uint8_t pmask,
                                                      uint8_t pot_idx,
                                                      uint8_t stab_idx,
                                                      const V2Head* v2 = nullptr) noexcept {
        constexpr int Rank = static_cast<int>(sizeof(fm.fm_bias[0]) / sizeof(fm.fm_bias[0][0]));
        if (fm.stage_enabled[st] == 0u) return 0;
        int16_t S[Rank];
        for (int f = 0; f < Rank; ++f) S[f] = fm.fm_bias[st][f];

        auto add_vec = [&](const int8_t* ptr) noexcept {
            for (int f = 0; f < Rank; ++f) S[f] = static_cast<int16_t>(S[f] + ptr[f]);
        };
        if constexpr (PatternVer == 4) {
            for (int p = 0;  p < 4;  ++p) add_vec(fm.v_pat[0][fast_mod_6561(eff[p])]);
            for (int p = 4;  p < 8;  ++p) add_vec(fm.v_pat[1][fast_mod_6561(eff[p])]);
            for (int p = 20; p < 24; ++p) add_vec(fm.v_pat[2][fast_mod_6561(eff[p])]);
            for (int p = 32; p < 34; ++p) add_vec(fm.v_pat[3][eff[p]]);
            for (int p = 34; p < 36; ++p) add_vec(fm.v_pat[4][eff[p]]);
        } else {
            for (int p = 0;  p < 4;  ++p) add_vec(fm.v_pat[0][fm_idx_lr5(eff[p])]);
            for (int p = 12; p < 16; ++p) add_vec(fm.v_pat[1][fm_idx_t3(eff[p])]);
            for (int p = 32; p < 36; ++p) add_vec(fm.v_pat[2][fm_idx_lr5(eff[p])]);
            for (int p = 44; p < 46; ++p) add_vec(fm.v_pat[3][fm_idx_lr5(eff[p])]);
            for (int p = 46; p < 48; ++p) add_vec(fm.v_pat[4][eff[p]]);
        }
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
        int32_t q3 = asr32<8>(dot + 128);
        if (v2 != nullptr && v2->enabled != 0u) {
            const auto& sv2 = v2->stages[st];
            constexpr int kHalf = Rank / 2;
            int32_t dot_v2 = 0;
            for (int j = 0; j < kHalf; ++j) {
                const int32_t s_lo_j = std::clamp<int32_t>(S[j], -1024, 1024);
                const int32_t s_hi_j = std::clamp<int32_t>(S[j + kHalf], -1024, 1024);
                const int32_t prod   = s_lo_j * s_hi_j;
                const int16_t pw_q   = static_cast<int16_t>(std::clamp<int32_t>(asr32<5>(prod + 16), -32768, 32767));
                dot_v2 += static_cast<int32_t>(sv2.gamma[j]) * static_cast<int32_t>(pw_q);
            }
            for (int f = 0; f < Rank; ++f) {
                const int32_t sc_f = std::clamp<int32_t>(S[f], -1024, 1024);
                dot_v2 += static_cast<int32_t>(sv2.beta[f]) * (sc_f * 4);
            }
            q3 += asr32<8>(dot_v2 + 128);
        }
        return q3;
    }

    static inline int32_t asr64_8(int64_t x) noexcept {
        if (x >= 0) return static_cast<int32_t>(static_cast<uint64_t>(x) >> 8);
        const uint64_t neg = 0ULL - static_cast<uint64_t>(x);
        const uint64_t q   = (neg + 255ULL) >> 8;
        return -static_cast<int32_t>(q);
    }

    template <typename DsTable, typename PatExtT = DualScreluPatExt32, typename L2HeadT = DualScreluL2Head>
    static inline int32_t eval_dual_screlu_q3_from_eff(const DsTable& ds,
                                                       int st,
                                                       const uint16_t eff[kNumPatterns],
                                                       uint8_t disc_p,
                                                       uint8_t pmask,
                                                       uint8_t pot_idx,
                                                       uint8_t stab_idx,
                                                       uint8_t my_mob = 0u,
                                                       uint8_t opp_mob = 0u,
                                                       const PatExtT* pat_ext = nullptr,
                                                       const L2HeadT* l2_head = nullptr) noexcept {
        if (ds.stage_enabled[st] == 0u) return 0;
        static constexpr int kRank = DsTable::kRank;
        const auto& sd = ds.stages[st];
        int16_t S[kRank];
        for (int f = 0; f < kRank; ++f) S[f] = sd.bias[f];

        auto add_vec = [&](const int8_t* ptr) noexcept {
            for (int f = 0; f < kRank; ++f) S[f] = static_cast<int16_t>(S[f] + ptr[f]);
        };
        if constexpr (PatternVer == 4) {
            for (int p = 0;  p < 4;  ++p) add_vec(ds.v_pat[0][fast_mod_6561(eff[p])]);
            for (int p = 4;  p < 8;  ++p) add_vec(ds.v_pat[1][fast_mod_6561(eff[p])]);
            for (int p = 20; p < 24; ++p) add_vec(ds.v_pat[2][fast_mod_6561(eff[p])]);
            for (int p = 32; p < 34; ++p) add_vec(ds.v_pat[3][eff[p]]);
            for (int p = 34; p < 36; ++p) add_vec(ds.v_pat[4][eff[p]]);
        } else {
            for (int p = 0;  p < 4;  ++p) add_vec(ds.v_pat[0][fm_idx_lr5(eff[p])]);
            for (int p = 12; p < 16; ++p) add_vec(ds.v_pat[1][fm_idx_t3(eff[p])]);
            for (int p = 32; p < 36; ++p) add_vec(ds.v_pat[2][fm_idx_lr5(eff[p])]);
            for (int p = 44; p < 46; ++p) add_vec(ds.v_pat[3][fm_idx_lr5(eff[p])]);
            for (int p = 46; p < 48; ++p) add_vec(ds.v_pat[4][eff[p]]);
            if constexpr (PatternVer == 3 && kRank == 32) {
                if (pat_ext != nullptr && pat_ext->enabled != 0u) {
                    for (int p = 36; p < 40; ++p) add_vec(pat_ext->v_pat_ext[0][fm_idx_lr5(eff[p])]);
                    for (int p = 40; p < 44; ++p) add_vec(pat_ext->v_pat_ext[1][fm_idx_lr5(eff[p])]);
                    for (int p = 52; p < 56; ++p) add_vec(pat_ext->v_pat_ext[2][eff[p]]);
                }
            }
        }
        if constexpr (!(PatternVer == 3 && kRank == 32)) {
            (void)pat_ext;
        }
        add_vec(ds.v_surplus[disc_p]);
        add_vec(ds.v_parity[pmask]);
        add_vec(ds.v_potmob[pot_idx]);
        add_vec(ds.v_estab[stab_idx]);
        if (ds.use_exact_mob != 0u) {
            add_vec(ds.v_mymob[my_mob]);
            add_vec(ds.v_oppmob[opp_mob]);
        }

        const bool use_l2 = (kRank == 32) && (l2_head != nullptr) &&
                            (l2_head->enabled != 0u) && (l2_head->stage_enabled[st] != 0u);
        int8_t u_q[64];
        int64_t dot = 0;
        for (int f = 0; f < kRank; ++f) {
            const int32_t sc   = std::clamp<int32_t>(S[f], -1024, 1024);
            const int16_t sq_q = static_cast<int16_t>(std::min<int32_t>((sc * sc + 16) >> 5, 32767));
            const int32_t w_ef = (sc >= 0) ? static_cast<int32_t>(sd.w_pos[f]) : static_cast<int32_t>(sd.w_neg[f]);
            dot += static_cast<int64_t>(w_ef) * static_cast<int64_t>(sq_q);
            if constexpr (kRank == 32) {
                if (use_l2) {
                    const int8_t u_mag = static_cast<int8_t>(std::min<int32_t>((static_cast<int32_t>(sq_q) + 128) >> 8, 127));
                    u_q[f]      = (sc > 0) ? u_mag : 0;
                    u_q[32 + f] = (sc < 0) ? u_mag : 0;
                }
            }
        }
        int32_t out = asr64_8(dot + 128);
        if constexpr (kRank == 32) {
            if (use_l2) {
                const auto& sd2 = l2_head->stages[st];
                int32_t dot2 = 0;
                for (int j = 0; j < kDsL2Dim; ++j) {
                    int32_t acc_j = 0;
                    for (int i = 0; i < 64; ++i) {
                        acc_j += static_cast<int32_t>(sd2.w1[j][i]) * static_cast<int32_t>(u_q[i]);
                    }
                    const int32_t z2_q6 = asr32<7>(acc_j + 64) + static_cast<int32_t>(sd2.b1[j]);
                    const int32_t c2_q6 = std::clamp<int32_t>(z2_q6, 0, 256);
                    const int32_t a2_q8 = (c2_q6 * c2_q6 + 8) >> 4;
                    dot2 += static_cast<int32_t>(sd2.w2[j]) * a2_q8;
                }
                out += asr32<8>(dot2 + 128);
            }
        } else {
            (void)u_q;
            (void)l2_head;
        }
        if (ds.use_exact_mob != 0u) {
            const int mdiff = 32 + static_cast<int>(my_mob) - static_cast<int>(opp_mob);
            out += static_cast<int32_t>(sd.lin_mymob[my_mob])
                 + static_cast<int32_t>(sd.lin_oppmob[opp_mob])
                 + static_cast<int32_t>(sd.lin_mob_diff[mdiff]);
        }
        return out;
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
        const auto& tbl = active_tables();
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
        apply_move_delta_copy(src.idx, dst.idx, sq, flipped, src.stm != 0u, nf, active_tables());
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
        const auto& tbl = active_tables();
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

    bool has_v3_pure_ds32() const noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            return ds32_pure_ptr_ != nullptr;
        } else {
            return false;
        }
    }

    // Ultra-fast d=1 NWS leaf evaluator:
    //   - Zero make/unmake mutation
    //   - Touches ONLY hot w[] (724 KiB) + L1 NL head (180 B)
    //   - NEVER reads cold var[] (returns sigma = 0)
    //   - Bit-exact match with evaluate() score (PV/NWS 100% consistent)
#if defined(__ARM_NEON) || defined(__aarch64__)
    template <bool UseFg>
    __attribute__((noinline, aligned(64)))
    int16_t eval_d1_child_v3_pure(const PreInvertedState& st, int sq, uint64_t flipped,
                                    uint64_t cP, uint64_t cO, int child_ply,
                                    int alpha, int beta, int fg_margin) const noexcept {
        uint8_t nf = 0u;
        uint16x8_t v0, v1, v2, v3, v4, v5, v6, v7;
        const auto& tbl = active_tables();
        const uintptr_t tbl_base = reinterpret_cast<uintptr_t>(tbl.delta_pow3.data());
        constexpr uintptr_t kRowBytes = sizeof(tbl.delta_pow3[0]);
        constexpr uintptr_t kX2Off = sizeof(tbl.delta_pow3);
        const uint16_t* dp_sq = reinterpret_cast<const uint16_t*>(tbl_base + static_cast<uintptr_t>(sq) * kRowBytes);
        const uint64_t f0 = ctz_or_64(flipped);
        const uint64_t f1_mask = flipped & (flipped - 1ULL);
        const uint64_t f1 = ctz_or_64(f1_mask);
        uint64_t f2_mask = f1_mask & (f1_mask - 1ULL);
        const uint16_t* dp2_0 = reinterpret_cast<const uint16_t*>(tbl_base + kX2Off + static_cast<uintptr_t>(f0) * kRowBytes);
        const uint16_t* dp2_1 = reinterpret_cast<const uint16_t*>(tbl_base + kX2Off + static_cast<uintptr_t>(f1) * kRowBytes);
        v0 = vaddq_u16(vaddq_u16(vld1q_u16(st.base +  0), vld1q_u16(dp_sq +  0)), vaddq_u16(vld1q_u16(dp2_0 +  0), vld1q_u16(dp2_1 +  0)));
        v1 = vaddq_u16(vaddq_u16(vld1q_u16(st.base +  8), vld1q_u16(dp_sq +  8)), vaddq_u16(vld1q_u16(dp2_0 +  8), vld1q_u16(dp2_1 +  8)));
        v2 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 16), vld1q_u16(dp_sq + 16)), vaddq_u16(vld1q_u16(dp2_0 + 16), vld1q_u16(dp2_1 + 16)));
        v3 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 24), vld1q_u16(dp_sq + 24)), vaddq_u16(vld1q_u16(dp2_0 + 24), vld1q_u16(dp2_1 + 24)));
        v4 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 32), vld1q_u16(dp_sq + 32)), vaddq_u16(vld1q_u16(dp2_0 + 32), vld1q_u16(dp2_1 + 32)));
        v5 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 40), vld1q_u16(dp_sq + 40)), vaddq_u16(vld1q_u16(dp2_0 + 40), vld1q_u16(dp2_1 + 40)));
        v6 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 48), vld1q_u16(dp_sq + 48)), vaddq_u16(vld1q_u16(dp2_0 + 48), vld1q_u16(dp2_1 + 48)));
        v7 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 56), vld1q_u16(dp_sq + 56)), vaddq_u16(vld1q_u16(dp2_0 + 56), vld1q_u16(dp2_1 + 56)));
        nf = static_cast<uint8_t>((flipped != 0ULL) + (f1_mask != 0ULL));
        if (__builtin_expect(f2_mask != 0ULL, 0)) {
            nf = static_cast<uint8_t>(2 + __builtin_popcountll(f2_mask));
            do {
                const int fsq = __builtin_ctzll(f2_mask);
                f2_mask &= (f2_mask - 1ULL);
                const uint16_t* dp2 = reinterpret_cast<const uint16_t*>(tbl_base + kX2Off + static_cast<uintptr_t>(fsq) * kRowBytes);
                v0 = vaddq_u16(v0, vld1q_u16(dp2 +  0));
                v1 = vaddq_u16(v1, vld1q_u16(dp2 +  8));
                v2 = vaddq_u16(v2, vld1q_u16(dp2 + 16));
                v3 = vaddq_u16(v3, vld1q_u16(dp2 + 24));
                v4 = vaddq_u16(v4, vld1q_u16(dp2 + 32));
                v5 = vaddq_u16(v5, vld1q_u16(dp2 + 40));
                v6 = vaddq_u16(v6, vld1q_u16(dp2 + 48));
                v7 = vaddq_u16(v7, vld1q_u16(dp2 + 56));
            } while (f2_mask);
        }
        const uint8_t child_disc_p = static_cast<uint8_t>(st.opp_discs - nf);
        const int st_id = stage_idx(child_ply);
        const auto& tab = active_stage(st_id);
        const StageMetaV3& meta = stage_meta_v3_[static_cast<size_t>(st_id)];
        int32_t total_q3 = v3_linear_q3_from_regs_8(tab, v0, v1, v2, v3, v4, v5, v6, v7, child_disc_p, &meta);
        if constexpr (UseFg) {
            const int32_t safe_margin = std::max(0, fg_margin);
            const int32_t pat_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
            const int32_t glob_pad = meta.glob_pad;
            const int32_t in1_base = (alpha - safe_margin - glob_pad) + 1;
            const uint32_t in1_span = static_cast<uint32_t>((beta + safe_margin + glob_pad) - in1_base);
            if (__builtin_expect(static_cast<uint32_t>(pat_sc - in1_base) >= in1_span, 1)) {
                return static_cast<int16_t>(pat_sc);
            }
            const uint8_t child_pmask = static_cast<uint8_t>(st.parity ^ kEvalClockQuadBit[static_cast<size_t>(sq)]);
            uint8_t pot_idx = 32u, stab_idx = 16u;
            compute_pot_and_estab_idx_neon(cP, cO, pot_idx, stab_idx);
            total_q3 += static_cast<int32_t>(meta.parity_lut[child_pmask])
                      + static_cast<int32_t>(meta.potmob_diff[pot_idx])
                      + static_cast<int32_t>(meta.edge_stab_diff[stab_idx]);
            const int32_t lin_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
            const int32_t in2_base = (alpha - safe_margin) + 1;
            const uint32_t in2_span = static_cast<uint32_t>((beta + safe_margin) - in2_base);
            if (static_cast<uint32_t>(lin_sc - in2_base) >= in2_span) {
                return static_cast<int16_t>(lin_sc);
            }
            if (((ds32_stage_mask_ >> st_id) & 1ULL) != 0ULL) {
                total_q3 += eval_ds32_pure_q3_from_regs<true>(
                    *ds32_pure_ptr_, st_id,
                    vreinterpretq_u64_u16(v0), vreinterpretq_u64_u16(v1),
                    vreinterpretq_u64_u16(v4), vreinterpretq_u64_u16(v5),
                    child_disc_p, child_pmask, pot_idx, stab_idx);
            }
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        } else {
            (void)alpha; (void)beta; (void)fg_margin;
            const uint8_t child_pmask = static_cast<uint8_t>(st.parity ^ kEvalClockQuadBit[static_cast<size_t>(sq)]);
            uint8_t pot_idx = 32u, stab_idx = 16u;
            compute_pot_and_estab_idx_neon(cP, cO, pot_idx, stab_idx);
            total_q3 += static_cast<int32_t>(meta.parity_lut[child_pmask])
                      + static_cast<int32_t>(meta.potmob_diff[pot_idx])
                      + static_cast<int32_t>(meta.edge_stab_diff[stab_idx]);
            if (((ds32_stage_mask_ >> st_id) & 1ULL) != 0ULL) {
                total_q3 += eval_ds32_pure_q3_from_regs<true>(
                    *ds32_pure_ptr_, st_id,
                    vreinterpretq_u64_u16(v0), vreinterpretq_u64_u16(v1),
                    vreinterpretq_u64_u16(v4), vreinterpretq_u64_u16(v5),
                    child_disc_p, child_pmask, pot_idx, stab_idx);
            }
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        }
    }

    // Fused parent-level d=1 NWS batch evaluator (hoists stage/meta/FastGate bounds/st.base across sibling children).
    // Returns: 0 = fail-low, 1 = beta cutoff (update killer/countermove), 2 = wipeout cP==0 (no node inc, no killer update).
    template <bool UseFg>
    __attribute__((noinline, aligned(64)))
    int eval_d1_nws_batch_v3_pure(uint64_t P, uint64_t O, const PreInvertedState& st,
                                  int child_ply, int parent_alpha, int fg_margin,
                                  const uint64_t* tiers, int n_tiers,
                                  uint64_t& nodes, int& best, uint8_t& best_sq) const noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
        const auto& tbl = active_tables();
        const uintptr_t tbl_base = reinterpret_cast<uintptr_t>(tbl.delta_pow3.data());
        constexpr uintptr_t kRowBytes = sizeof(tbl.delta_pow3[0]);
        constexpr uintptr_t kX2Off = sizeof(tbl.delta_pow3);
        const int st_id = stage_idx(child_ply);
        const auto& tab = active_stage(st_id);
        const StageMetaV3& meta = stage_meta_v3_[static_cast<size_t>(st_id)];
        const bool ds_on = (((ds32_stage_mask_ >> st_id) & 1ULL) != 0ULL);
        const DualScreluTable32* ds_ptr = ds32_pure_ptr_;
        const uint8_t st_opp_discs = st.opp_discs;
        const uint8_t st_parity = st.parity;

        const int32_t child_alpha = -parent_alpha - 1;
        const int32_t child_beta  = -parent_alpha;
        const int32_t safe_margin = std::max(0, fg_margin);
        const int32_t in1_base = (child_alpha - safe_margin - meta.glob_pad) + 1;
        const uint32_t in1_span = static_cast<uint32_t>((child_beta + safe_margin + meta.glob_pad) - in1_base);
        const int32_t in2_base = (child_alpha - safe_margin) + 1;
        const uint32_t in2_span = static_cast<uint32_t>((child_beta + safe_margin) - in2_base);

        const bb::FlipContextHybrid fctx(P, O);
        for (int ti = 0; ti < n_tiers; ++ti) {
            uint64_t cur_m = tiers[ti];
            while (cur_m != 0ULL) {
                const int sq = bb::ctz(cur_m);
                cur_m &= (cur_m - 1ULL);
                const uint64_t flipped = fctx.calc_flip_unchecked(sq);
                const uint64_t cP = O ^ flipped;
                if (__builtin_expect(cP == 0ULL, 0)) {
                    best = SCORE_MAX;
                    best_sq = static_cast<uint8_t>(sq);
                    return 2;
                }
                const uint64_t cO = P ^ flipped ^ (1ULL << sq);
                ++nodes;

                const uint16_t* dp_sq = reinterpret_cast<const uint16_t*>(tbl_base + static_cast<uintptr_t>(sq) * kRowBytes);
                const uint64_t f0 = ctz_or_64(flipped);
                const uint64_t f1_mask = flipped & (flipped - 1ULL);
                const uint64_t f1 = ctz_or_64(f1_mask);
                uint64_t f2_mask = f1_mask & (f1_mask - 1ULL);
                const uint16_t* dp2_0 = reinterpret_cast<const uint16_t*>(tbl_base + kX2Off + static_cast<uintptr_t>(f0) * kRowBytes);
                const uint16_t* dp2_1 = reinterpret_cast<const uint16_t*>(tbl_base + kX2Off + static_cast<uintptr_t>(f1) * kRowBytes);
                uint16x8_t v0 = vaddq_u16(vaddq_u16(vld1q_u16(st.base +  0), vld1q_u16(dp_sq +  0)), vaddq_u16(vld1q_u16(dp2_0 +  0), vld1q_u16(dp2_1 +  0)));
                uint16x8_t v1 = vaddq_u16(vaddq_u16(vld1q_u16(st.base +  8), vld1q_u16(dp_sq +  8)), vaddq_u16(vld1q_u16(dp2_0 +  8), vld1q_u16(dp2_1 +  8)));
                uint16x8_t v2 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 16), vld1q_u16(dp_sq + 16)), vaddq_u16(vld1q_u16(dp2_0 + 16), vld1q_u16(dp2_1 + 16)));
                uint16x8_t v3 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 24), vld1q_u16(dp_sq + 24)), vaddq_u16(vld1q_u16(dp2_0 + 24), vld1q_u16(dp2_1 + 24)));
                uint16x8_t v4 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 32), vld1q_u16(dp_sq + 32)), vaddq_u16(vld1q_u16(dp2_0 + 32), vld1q_u16(dp2_1 + 32)));
                uint16x8_t v5 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 40), vld1q_u16(dp_sq + 40)), vaddq_u16(vld1q_u16(dp2_0 + 40), vld1q_u16(dp2_1 + 40)));
                uint16x8_t v6 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 48), vld1q_u16(dp_sq + 48)), vaddq_u16(vld1q_u16(dp2_0 + 48), vld1q_u16(dp2_1 + 48)));
                uint16x8_t v7 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 56), vld1q_u16(dp_sq + 56)), vaddq_u16(vld1q_u16(dp2_0 + 56), vld1q_u16(dp2_1 + 56)));
                uint8_t nf = static_cast<uint8_t>((flipped != 0ULL) + (f1_mask != 0ULL));
                if (__builtin_expect(f2_mask != 0ULL, 0)) {
                    nf = static_cast<uint8_t>(2 + __builtin_popcountll(f2_mask));
                    do {
                        const int fsq = __builtin_ctzll(f2_mask);
                        f2_mask &= (f2_mask - 1ULL);
                        const uint16_t* dp2 = reinterpret_cast<const uint16_t*>(tbl_base + kX2Off + static_cast<uintptr_t>(fsq) * kRowBytes);
                        v0 = vaddq_u16(v0, vld1q_u16(dp2 +  0));
                        v1 = vaddq_u16(v1, vld1q_u16(dp2 +  8));
                        v2 = vaddq_u16(v2, vld1q_u16(dp2 + 16));
                        v3 = vaddq_u16(v3, vld1q_u16(dp2 + 24));
                        v4 = vaddq_u16(v4, vld1q_u16(dp2 + 32));
                        v5 = vaddq_u16(v5, vld1q_u16(dp2 + 40));
                        v6 = vaddq_u16(v6, vld1q_u16(dp2 + 48));
                        v7 = vaddq_u16(v7, vld1q_u16(dp2 + 56));
                    } while (f2_mask);
                }
                const uint8_t child_disc_p = static_cast<uint8_t>(st_opp_discs - nf);
                int32_t total_q3 = v3_linear_q3_from_regs_8(tab, v0, v1, v2, v3, v4, v5, v6, v7, child_disc_p, &meta);
                int32_t child_sc;
                if constexpr (UseFg) {
                    const int32_t pat_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                    if (__builtin_expect(static_cast<uint32_t>(pat_sc - in1_base) >= in1_span, 1)) {
                        child_sc = pat_sc;
                    } else {
                        const uint8_t child_pmask = static_cast<uint8_t>(st_parity ^ kEvalClockQuadBit[static_cast<size_t>(sq)]);
                        uint8_t pot_idx = 32u, stab_idx = 16u;
                        compute_pot_and_estab_idx_neon(cP, cO, pot_idx, stab_idx);
                        total_q3 += static_cast<int32_t>(meta.parity_lut[child_pmask])
                                  + static_cast<int32_t>(meta.potmob_diff[pot_idx])
                                  + static_cast<int32_t>(meta.edge_stab_diff[stab_idx]);
                        const int32_t lin_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                        if (static_cast<uint32_t>(lin_sc - in2_base) >= in2_span) {
                            child_sc = lin_sc;
                        } else {
                            if (ds_on) {
                                total_q3 += eval_ds32_pure_q3_from_regs<true>(
                                    *ds_ptr, st_id,
                                    vreinterpretq_u64_u16(v0), vreinterpretq_u64_u16(v1),
                                    vreinterpretq_u64_u16(v4), vreinterpretq_u64_u16(v5),
                                    child_disc_p, child_pmask, pot_idx, stab_idx);
                            }
                            child_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                        }
                    }
                } else {
                    const uint8_t child_pmask = static_cast<uint8_t>(st_parity ^ kEvalClockQuadBit[static_cast<size_t>(sq)]);
                    uint8_t pot_idx = 32u, stab_idx = 16u;
                    compute_pot_and_estab_idx_neon(cP, cO, pot_idx, stab_idx);
                    total_q3 += static_cast<int32_t>(meta.parity_lut[child_pmask])
                              + static_cast<int32_t>(meta.potmob_diff[pot_idx])
                              + static_cast<int32_t>(meta.edge_stab_diff[stab_idx]);
                    if (ds_on) {
                        total_q3 += eval_ds32_pure_q3_from_regs<true>(
                            *ds_ptr, st_id,
                            vreinterpretq_u64_u16(v0), vreinterpretq_u64_u16(v1),
                            vreinterpretq_u64_u16(v4), vreinterpretq_u64_u16(v5),
                            child_disc_p, child_pmask, pot_idx, stab_idx);
                    }
                    child_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                }
                const int sc = -child_sc;
                if (sc > best) {
                    best = sc;
                    best_sq = static_cast<uint8_t>(sq);
                    if (best > parent_alpha) {
                        return 1;
                    }
                }
            }
        }
        return 0;
        } else {
            (void)P; (void)O; (void)st; (void)child_ply; (void)parent_alpha; (void)fg_margin;
            (void)tiers; (void)n_tiers; (void)nodes; (void)best; (void)best_sq;
            return 0;
        }
    }
#endif

    EvalOutput evaluate_d1_child(const PreInvertedState& st, int sq, uint64_t flipped,
                                 uint64_t cP, uint64_t cO, int child_ply,
                                 int alpha, int beta, int fg_margin,
                                 bool use_fg, uint64_t c_moves = ~0ULL) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        if constexpr (PatternVer == 3 && !CanonD4) {
            if (ds32_pure_ptr_ != nullptr) {
                const int16_t sc = use_fg
                    ? eval_d1_child_v3_pure<true>(st, sq, flipped, cP, cO, child_ply, alpha, beta, fg_margin)
                    : eval_d1_child_v3_pure<false>(st, sq, flipped, cP, cO, child_ply, alpha, beta, fg_margin);
                return EvalOutput{sc, 0u};
            }
        }
        uint8_t nf = 0u;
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
        int16_t sc;
        if constexpr (PatternVer >= 3) {
            if (use_fg) {
                bool lazy_hit = false;
                sc = eval_score_from_regs_lazy(child_ply, v, child_disc_p, child_disc_o, cP, cO, child_pmask,
                                               alpha, beta, fg_margin, lazy_hit, c_moves);
            } else {
                sc = eval_score_from_regs(child_ply, v, child_disc_p, child_disc_o, cP, cO, child_pmask, c_moves);
            }
        } else {
            (void)alpha; (void)beta; (void)fg_margin; (void)use_fg;
            sc = eval_score_from_regs(child_ply, v, child_disc_p, child_disc_o, cP, cO, child_pmask, c_moves);
        }
        return EvalOutput{sc, 0u};
#else
        uint8_t nf = 0u;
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
        int16_t sc;
        if constexpr (PatternVer >= 3) {
            if (use_fg) {
                bool lazy_hit = false;
                sc = eval_score_from_eff_lazy(child_ply, eff, child_disc_p, child_disc_o, cP, cO, child_pmask,
                                              alpha, beta, fg_margin, lazy_hit, c_moves);
            } else {
                sc = eval_score_from_eff(child_ply, eff, child_disc_p, child_disc_o, cP, cO, child_pmask, c_moves);
            }
        } else {
            (void)alpha; (void)beta; (void)fg_margin; (void)use_fg;
            sc = eval_score_from_eff(child_ply, eff, child_disc_p, child_disc_o, cP, cO, child_pmask, c_moves);
        }
        return EvalOutput{sc, 0u};
#endif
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

    // Phase E35-A: Two-stage Lazy-NL Static-MPC evaluation from prepared d=2 state (NEON == Scalar bit-exact)
    int16_t eval_score_from_d2_state_lazy(int ply, const PreInvertedState& d2_st,
                                          int cut_lo, int cut_hi, int fg_margin) const noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            if (ds32_pure_ptr_ != nullptr) {
                const int st_id = stage_idx(ply);
                const auto& tab = active_stage(st_id);
                const StageMetaV3& meta = stage_meta_v3_[static_cast<size_t>(st_id)];
#if defined(__ARM_NEON) || defined(__aarch64__)
                const uint16x8_t v0 = vld1q_u16(d2_st.base + 0);
                const uint16x8_t v1 = vld1q_u16(d2_st.base + 8);
                const uint16x8_t v2 = vld1q_u16(d2_st.base + 16);
                const uint16x8_t v3 = vld1q_u16(d2_st.base + 24);
                const uint16x8_t v4 = vld1q_u16(d2_st.base + 32);
                const uint16x8_t v5 = vld1q_u16(d2_st.base + 40);
                const uint16x8_t v6 = vld1q_u16(d2_st.base + 48);
                const uint16x8_t v7 = vld1q_u16(d2_st.base + 56);
                int32_t total_q3 = v3_linear_q3_from_regs_8(tab, v0, v1, v2, v3, v4, v5, v6, v7, d2_st.my_discs, &meta);
#else
                int32_t total_q3 = v3_linear_q3_from_eff(tab, d2_st.base, d2_st.my_discs);
#endif
                const int32_t m1 = std::max(0, fg_margin);
                const int32_t m0 = m1 + meta.glob_pad;
                const int32_t pat_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                if (pat_sc <= cut_lo - m0 || pat_sc >= cut_hi + m0 ||
                    (pat_sc >= cut_lo + m0 && pat_sc <= cut_hi - m0)) {
                    return static_cast<int16_t>(pat_sc);
                }
                uint8_t pot_idx = 32u, stab_idx = 16u;
#if defined(__ARM_NEON) || defined(__aarch64__)
                compute_pot_and_estab_idx_neon(d2_st.P, d2_st.O, pot_idx, stab_idx);
#else
                compute_pot_and_estab_idx_scalar(d2_st.P, d2_st.O, pot_idx, stab_idx);
#endif
                total_q3 += static_cast<int32_t>(meta.parity_lut[d2_st.parity])
                          + static_cast<int32_t>(meta.potmob_diff[pot_idx])
                          + static_cast<int32_t>(meta.edge_stab_diff[stab_idx]);
                const int32_t lin_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                if (lin_sc <= cut_lo - m1 || lin_sc >= cut_hi + m1 ||
                    (lin_sc >= cut_lo + m1 && lin_sc <= cut_hi - m1)) {
                    return static_cast<int16_t>(lin_sc);
                }
                if (((ds32_stage_mask_ >> st_id) & 1ULL) != 0ULL) {
#if defined(__ARM_NEON) || defined(__aarch64__)
                    total_q3 += eval_ds32_pure_q3_from_regs<true>(
                        *ds32_pure_ptr_, st_id,
                        vreinterpretq_u64_u16(v0), vreinterpretq_u64_u16(v1),
                        vreinterpretq_u64_u16(v4), vreinterpretq_u64_u16(v5),
                        d2_st.my_discs, d2_st.parity, pot_idx, stab_idx);
#else
                    total_q3 += eval_dual_screlu_q3_from_eff(
                        *ds32_pure_ptr_, st_id, d2_st.base, d2_st.my_discs, d2_st.parity, pot_idx, stab_idx);
#endif
                }
                return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
            }
        }
        if constexpr (PatternVer >= 3) {
            const bool use_ds   = use_nl_head_ && weights_->has_dual_screlu();
            const bool use_fm8  = use_nl_head_ && !use_ds && weights_->has_folded_fm8();
            const bool use_fm16 = use_nl_head_ && !use_ds && !use_fm8 && weights_->has_folded_fm16();
            if (use_ds || use_fm8 || use_fm16) {
                const int st_id = stage_idx(ply);
                const auto& tab = [&]() -> const auto& {
                    if constexpr (CanonD4) return weights_->canon_stages[static_cast<size_t>(st_id)];
                    else return weights_->stages[static_cast<size_t>(st_id)];
                }();
#if defined(__ARM_NEON) || defined(__aarch64__)
                uint16x8_t v[kNumNeonRegs];
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    v[k] = vld1q_u16(d2_st.base + k * 8);
                }
                int32_t total_q3 = v3_linear_q3_from_regs(tab, v, d2_st.my_discs);
#else
                int32_t total_q3 = v3_linear_q3_from_eff(tab, d2_st.base, d2_st.my_discs);
#endif
                const int32_t m1 = std::max(0, fg_margin);
                const int32_t m0 = m1 + stage_max_glob_units_[static_cast<size_t>(st_id)];
                const int32_t pat_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                if (pat_sc <= cut_lo - m0 || pat_sc >= cut_hi + m0 ||
                    (pat_sc >= cut_lo + m0 && pat_sc <= cut_hi - m0)) {
                    return static_cast<int16_t>(pat_sc);
                }
                uint8_t pot_idx = 32u, stab_idx = 16u;
#if defined(__ARM_NEON) || defined(__aarch64__)
                compute_pot_and_estab_idx_neon(d2_st.P, d2_st.O, pot_idx, stab_idx);
#else
                compute_pot_and_estab_idx_scalar(d2_st.P, d2_st.O, pot_idx, stab_idx);
#endif
                total_q3 += static_cast<int32_t>(tab.parity_lut[d2_st.parity])
                          + static_cast<int32_t>(tab.potmob_diff[pot_idx])
                          + static_cast<int32_t>(tab.edge_stab_diff[stab_idx]);
                const int32_t lin_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                if (lin_sc <= cut_lo - m1 || lin_sc >= cut_hi + m1 ||
                    (lin_sc >= cut_lo + m1 && lin_sc <= cut_hi - m1)) {
                    return static_cast<int16_t>(lin_sc);
                }
#if defined(__ARM_NEON) || defined(__aarch64__)
                if (use_ds) {
                    auto run_ds = [&](const auto& ds) noexcept -> int32_t {
                        uint8_t my_mob = 0u, opp_mob = 0u;
                        if (ds.use_exact_mob != 0u) {
                            my_mob  = mob_idx(bb::get_moves(d2_st.P, d2_st.O));
                            opp_mob = mob_idx(bb::get_moves(d2_st.O, d2_st.P));
                        }
                        return eval_dual_screlu_q3_from_regs(
                            ds, st_id, v, d2_st.my_discs, d2_st.parity, pot_idx, stab_idx, my_mob, opp_mob,
                            weights_->ds_pat_ext_ptr(), weights_->ds_l2_ptr());
                    };
                    total_q3 += weights_->has_dual_screlu32()
                        ? run_ds(weights_->ds_table32[0])
                        : run_ds(weights_->ds_table[0]);
                } else if (use_fm8) {
                    total_q3 += eval_folded_fm_q3_from_regs(
                        weights_->fm_table8[0], st_id, v, d2_st.my_discs, d2_st.parity, pot_idx, stab_idx,
                        weights_->fm_v2_ptr8());
                } else {
                    total_q3 += eval_folded_fm_q3_from_regs(
                        weights_->fm_table[0], st_id, v, d2_st.my_discs, d2_st.parity, pot_idx, stab_idx,
                        weights_->fm_v2_ptr16());
                }
#else
                if (use_ds) {
                    auto run_ds = [&](const auto& ds) noexcept -> int32_t {
                        uint8_t my_mob = 0u, opp_mob = 0u;
                        if (ds.use_exact_mob != 0u) {
                            my_mob  = mob_idx(bb::get_moves(d2_st.P, d2_st.O));
                            opp_mob = mob_idx(bb::get_moves(d2_st.O, d2_st.P));
                        }
                        return eval_dual_screlu_q3_from_eff(
                            ds, st_id, d2_st.base, d2_st.my_discs, d2_st.parity, pot_idx, stab_idx, my_mob, opp_mob,
                            weights_->ds_pat_ext_ptr(), weights_->ds_l2_ptr());
                    };
                    total_q3 += weights_->has_dual_screlu32()
                        ? run_ds(weights_->ds_table32[0])
                        : run_ds(weights_->ds_table[0]);
                } else if (use_fm8) {
                    total_q3 += eval_folded_fm_q3_from_eff(
                        weights_->fm_table8[0], st_id, d2_st.base, d2_st.my_discs, d2_st.parity, pot_idx, stab_idx,
                        weights_->fm_v2_ptr8());
                } else {
                    total_q3 += eval_folded_fm_q3_from_eff(
                        weights_->fm_table[0], st_id, d2_st.base, d2_st.my_discs, d2_st.parity, pot_idx, stab_idx,
                        weights_->fm_v2_ptr16());
                }
#endif
                return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
            }
        }
        (void)cut_lo; (void)cut_hi; (void)fg_margin;
        return eval_score_from_d2_state(ply, d2_st);
    }

    EvalOutput evaluate_with_moves(uint64_t /*P*/, uint64_t /*O*/, int ply,
                                   uint64_t mP_known) const noexcept {
        if (!use_sigma_) {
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
            return EvalOutput{eval_score_from_regs(ply, v, cur.p_cnt, cur.o_cnt, cur.cur_P, cur.cur_O, cur.parity, mP_known), 0u};
#else
            alignas(16) uint16_t eff[kNumPatterns];
            compute_current_eff(eff);
            return EvalOutput{eval_score_from_eff(ply, eff, cur.p_cnt, cur.o_cnt, cur.cur_P, cur.cur_O, cur.parity, mP_known), 0u};
#endif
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
        return eval_full_with_sigma_from_regs(ply, v, cur.p_cnt, cur.o_cnt, cur.cur_P, cur.cur_O, cur.parity, mP_known);
#else
        alignas(16) uint16_t eff[kNumPatterns];
        compute_current_eff(eff);
        return eval_full_with_sigma(ply, eff, cur.p_cnt, cur.o_cnt, cur.cur_P, cur.cur_O, cur.parity, mP_known);
#endif
    }

    EvalOutput evaluate(uint64_t P, uint64_t O, int ply) const noexcept {
        return evaluate_with_moves(P, O, ply, ~0ULL);
    }

    EvalOutput evaluate_stateless(uint64_t P, uint64_t O, int ply) const noexcept {
        alignas(16) uint16_t eff[kNumPatterns];
        extract_indices_with_tables(P, O, eff, active_tables());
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
        if constexpr (CanonD4) {
            for (int p = 0; p < kNumPatterns; ++p) {
                const auto& pd = tbl.pats[static_cast<size_t>(p)];
                uint32_t idx = 0u;
                for (int c = 0; c < static_cast<int>(pd.num_cells); ++c) {
                    idx += static_cast<uint32_t>(trit[pd.cells[c]]) *
                           static_cast<uint32_t>(tbl.delta_pow3[pd.cells[c]][static_cast<size_t>(p)]);
                }
                eff[p] = static_cast<uint16_t>(idx);
            }
        } else {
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
        }

        const uint8_t disc_p = kHasSurplus ? static_cast<uint8_t>(bb::popcount(P)) : 0u;
        const uint8_t disc_o = kHasGlobalFeats ? static_cast<uint8_t>(bb::popcount(O)) : 0u;
        const uint8_t pmask  = kHasGlobalFeats ? quad_parity_mask(P, O) : 0u;
        const auto&   tab    = [&]() -> const auto& {
            if constexpr (CanonD4) return weights_->canon_stages[static_cast<size_t>(stage_idx(ply))];
            else return weights_->stages[static_cast<size_t>(stage_idx(ply))];
        }();

        int16_t sc = 0;
        if constexpr (PatternVer >= 3) {
            int32_t total_q3 = v3_linear_q3_from_eff(tab, eff, disc_p);
            uint8_t pot_idx = 32u, stab_idx = 16u;
            compute_pot_and_estab_idx_scalar(P, O, pot_idx, stab_idx);
            total_q3 += static_cast<int32_t>(tab.parity_lut[pmask])
                      + static_cast<int32_t>(tab.potmob_diff[pot_idx])
                      + static_cast<int32_t>(tab.edge_stab_diff[stab_idx]);
            if (use_nl_head_) {
                if (weights_->has_dual_screlu()) {
                    auto run_ds = [&](const auto& ds) noexcept -> int32_t {
                        uint8_t my_mob = 0u, opp_mob = 0u;
                        if (ds.use_exact_mob != 0u) {
                            my_mob  = mob_idx(bb::get_moves(P, O));
                            opp_mob = mob_idx(bb::get_moves(O, P));
                        }
                        return eval_dual_screlu_q3_from_eff(
                            ds, stage_idx(ply), eff, disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob,
                            weights_->ds_pat_ext_ptr(), weights_->ds_l2_ptr());
                    };
                    total_q3 += weights_->has_dual_screlu32()
                        ? run_ds(weights_->ds_table32[0])
                        : run_ds(weights_->ds_table[0]);
                } else if (weights_->has_folded_fm8()) {
                    total_q3 += eval_folded_fm_q3_from_eff(
                        weights_->fm_table8[0], stage_idx(ply), eff, disc_p, pmask, pot_idx, stab_idx,
                        weights_->fm_v2_ptr8());
                } else if (weights_->has_folded_fm16()) {
                    total_q3 += eval_folded_fm_q3_from_eff(
                        weights_->fm_table[0], stage_idx(ply), eff, disc_p, pmask, pot_idx, stab_idx,
                        weights_->fm_v2_ptr16());
                } else if constexpr (kHasQuadBilinear) {
                    if (tab.qb_enabled) {
                        total_q3 += eval_quad_bilinear_q3(tab, eff, pmask, disc_p, disc_o);
                    }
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

    EvalOutput evaluate_lazy_with_moves(uint64_t P, uint64_t O, int ply,
                                        uint64_t mP_known,
                                        int alpha, int beta, int margin,
                                        bool& out_lazy_hit) const noexcept {
        if constexpr (PatternVer >= 3) {
            if (use_nl_head_) {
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
                const int16_t sc = eval_score_from_regs_lazy(
                    ply, v, cur.p_cnt, cur.o_cnt, cur.cur_P, cur.cur_O, cur.parity,
                    alpha, beta, margin, out_lazy_hit, mP_known);
                if (out_lazy_hit) return EvalOutput{sc, 0u};
                const uint16_t sig = use_sigma_ ? compute_sigma_from_regs(ply, v) : 0u;
                return EvalOutput{sc, sig};
#else
                alignas(16) uint16_t eff[kNumPatterns];
                compute_current_eff(eff);
                const int16_t sc = eval_score_from_eff_lazy(
                    ply, eff, cur.p_cnt, cur.o_cnt, cur.cur_P, cur.cur_O, cur.parity,
                    alpha, beta, margin, out_lazy_hit, mP_known);
                if (out_lazy_hit) return EvalOutput{sc, 0u};
                uint16_t sig = 0u;
                if (use_sigma_) {
                    const auto& tbl = tables();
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
#endif
            }
        }
        (void)alpha; (void)beta; (void)margin;
        out_lazy_hit = false;
        return evaluate_with_moves(P, O, ply, mP_known);
    }

    EvalOutput evaluate_lazy(uint64_t P, uint64_t O, int ply,
                             int alpha, int beta, int margin,
                             bool& out_lazy_hit) const noexcept {
        return evaluate_lazy_with_moves(P, O, ply, ~0ULL, alpha, beta, margin, out_lazy_hit);
    }

    // Helper for training / diagnostics: extract exact 64 effective indices from (P, O)
    static void extract_indices_with_tables(uint64_t P, uint64_t O, uint16_t out_eff[kNumPatterns],
                                            const PatternTables& tbl) noexcept {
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

    static void extract_indices(uint64_t P, uint64_t O, uint16_t out_eff[kNumPatterns]) noexcept {
        extract_indices_with_tables(P, O, out_eff, tables());
    }

private:
    static void apply_move_delta_copy(const uint16_t* src, uint16_t* dst,
                                      int sq, uint64_t flipped, bool add_dir,
                                      uint8_t& out_nf,
                                      const PatternTables& tbl = kTables) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        const uintptr_t tbl_base = reinterpret_cast<uintptr_t>(tbl.delta_pow3.data());
        constexpr uintptr_t kRowBytes = sizeof(tbl.delta_pow3[0]);
        constexpr uintptr_t kX2Off = sizeof(tbl.delta_pow3);
        const uint16_t* dp_sq = reinterpret_cast<const uint16_t*>(tbl_base + static_cast<uintptr_t>(sq) * kRowBytes);
        const uint64_t f0 = ctz_or_64(flipped);
        const uint64_t f1_mask = flipped & (flipped - 1ULL);
        const uint64_t f1 = ctz_or_64(f1_mask);
        uint64_t f2_mask = f1_mask & (f1_mask - 1ULL);
        const uint16_t* dp2_0 = reinterpret_cast<const uint16_t*>(tbl_base + kX2Off + static_cast<uintptr_t>(f0) * kRowBytes);
        const uint16_t* dp2_1 = reinterpret_cast<const uint16_t*>(tbl_base + kX2Off + static_cast<uintptr_t>(f1) * kRowBytes);
        uint16x8_t d[kNumNeonRegs];
        for (int k = 0; k < kNumNeonRegs; ++k) {
            const int off = k * 8;
            d[k] = vaddq_u16(vld1q_u16(dp_sq + off),
                             vaddq_u16(vld1q_u16(dp2_0 + off), vld1q_u16(dp2_1 + off)));
        }
        out_nf = static_cast<uint8_t>((flipped != 0ULL) + (f1_mask != 0ULL));
        if (__builtin_expect(f2_mask != 0ULL, 0)) {
            out_nf = static_cast<uint8_t>(2 + __builtin_popcountll(f2_mask));
            do {
                const int fsq = __builtin_ctzll(f2_mask);
                f2_mask &= (f2_mask - 1ULL);
                const uint16_t* dp2 = reinterpret_cast<const uint16_t*>(tbl_base + kX2Off + static_cast<uintptr_t>(fsq) * kRowBytes);
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    d[k] = vaddq_u16(d[k], vld1q_u16(dp2 + k * 8));
                }
            } while (f2_mask);
        }
        if (add_dir) {
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                vst1q_u16(dst + off, vaddq_u16(vld1q_u16(src + off), d[k]));
            }
        } else {
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                vst1q_u16(dst + off, vsubq_u16(vld1q_u16(src + off), d[k]));
            }
        }
#else
        std::memcpy(dst, src, kNumPatterns * sizeof(uint16_t));
        const uint8_t cnt = tbl.sq_count[static_cast<size_t>(sq)];
        const auto& lst   = tbl.sq_updates[static_cast<size_t>(sq)];
        uint8_t nf = 0u;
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
        out_nf = nf;
#endif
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
        const auto& tbl = active_tables();
        const uintptr_t tbl_base = reinterpret_cast<uintptr_t>(tbl.delta_pow3.data());
        constexpr uintptr_t kRowBytes = sizeof(tbl.delta_pow3[0]);
        constexpr uintptr_t kX2Off = sizeof(tbl.delta_pow3);
        const uint16_t* dp_sq = reinterpret_cast<const uint16_t*>(tbl_base + static_cast<uintptr_t>(sq) * kRowBytes);
        const uint64_t f0 = ctz_or_64(flipped);
        const uint64_t f1_mask = flipped & (flipped - 1ULL);
        const uint64_t f1 = ctz_or_64(f1_mask);
        uint64_t f2_mask = f1_mask & (f1_mask - 1ULL);
        const uint16_t* dp2_0 = reinterpret_cast<const uint16_t*>(tbl_base + kX2Off + static_cast<uintptr_t>(f0) * kRowBytes);
        const uint16_t* dp2_1 = reinterpret_cast<const uint16_t*>(tbl_base + kX2Off + static_cast<uintptr_t>(f1) * kRowBytes);
        for (int k = 0; k < kNumNeonRegs; ++k) {
            const int off = k * 8;
            const uint16x8_t sum_f = vaddq_u16(vld1q_u16(dp2_0 + off), vld1q_u16(dp2_1 + off));
            v[k] = vaddq_u16(vaddq_u16(vld1q_u16(st.base + off), vld1q_u16(dp_sq + off)), sum_f);
        }
        out_nf = static_cast<uint8_t>((flipped != 0ULL) + (f1_mask != 0ULL));
        if (__builtin_expect(f2_mask != 0ULL, 0)) {
            out_nf = static_cast<uint8_t>(2 + __builtin_popcountll(f2_mask));
            do {
                const int fsq = __builtin_ctzll(f2_mask);
                f2_mask &= (f2_mask - 1ULL);
                const uint16_t* dp2 = reinterpret_cast<const uint16_t*>(tbl_base + kX2Off + static_cast<uintptr_t>(fsq) * kRowBytes);
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    v[k] = vaddq_u16(v[k], vld1q_u16(dp2 + k * 8));
                }
            } while (f2_mask);
        }
    }

    inline void compute_d2_to_d1_regs(const PreInvertedState& e2, int sq, uint64_t flipped,
                                      uint16x8_t v[kNumNeonRegs], uint8_t& out_nf) const noexcept {
        const auto& tbl = active_tables();
        const uintptr_t tbl_base = reinterpret_cast<uintptr_t>(tbl.delta_pow3.data());
        constexpr uintptr_t kRowBytes = sizeof(tbl.delta_pow3[0]);
        constexpr uintptr_t kX2Off = sizeof(tbl.delta_pow3);
        const uint16_t* dp_sq = reinterpret_cast<const uint16_t*>(tbl_base + static_cast<uintptr_t>(sq) * kRowBytes);
        const uint64_t f0 = ctz_or_64(flipped);
        const uint64_t f1_mask = flipped & (flipped - 1ULL);
        const uint64_t f1 = ctz_or_64(f1_mask);
        uint64_t f2_mask = f1_mask & (f1_mask - 1ULL);
        const uint16_t* dp2_0 = reinterpret_cast<const uint16_t*>(tbl_base + kX2Off + static_cast<uintptr_t>(f0) * kRowBytes);
        const uint16_t* dp2_1 = reinterpret_cast<const uint16_t*>(tbl_base + kX2Off + static_cast<uintptr_t>(f1) * kRowBytes);
        for (int k = 0; k < kNumNeonRegs; ++k) {
            const int off = k * 8;
            const uint16x8_t sum_f = vaddq_u16(vld1q_u16(dp2_0 + off), vld1q_u16(dp2_1 + off));
            v[k] = vsubq_u16(vsubq_u16(vld1q_u16(e2.base + off), vld1q_u16(dp_sq + off)), sum_f);
        }
        out_nf = static_cast<uint8_t>((flipped != 0ULL) + (f1_mask != 0ULL));
        if (__builtin_expect(f2_mask != 0ULL, 0)) {
            out_nf = static_cast<uint8_t>(2 + __builtin_popcountll(f2_mask));
            do {
                const int fsq = __builtin_ctzll(f2_mask);
                f2_mask &= (f2_mask - 1ULL);
                const uint16_t* dp2 = reinterpret_cast<const uint16_t*>(tbl_base + kX2Off + static_cast<uintptr_t>(fsq) * kRowBytes);
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    v[k] = vsubq_u16(v[k], vld1q_u16(dp2 + k * 8));
                }
            } while (f2_mask);
        }
    }

    __attribute__((always_inline)) static inline int32_t sum4_same_type(const int16_t* base, uint64_t q) noexcept {
        return static_cast<int32_t>(base[static_cast<uint16_t>(q)])
             + static_cast<int32_t>(base[static_cast<uint16_t>(q >> 16)])
             + static_cast<int32_t>(base[static_cast<uint16_t>(q >> 32)])
             + static_cast<int32_t>(base[static_cast<uint16_t>(q >> 48)]);
    }

    __attribute__((always_inline)) static inline int32_t sum4_same_type_i8(const int8_t* base, uint64_t q) noexcept {
        return static_cast<int32_t>(base[static_cast<uint16_t>(q)])
             + static_cast<int32_t>(base[static_cast<uint16_t>(q >> 16)])
             + static_cast<int32_t>(base[static_cast<uint16_t>(q >> 32)])
             + static_cast<int32_t>(base[static_cast<uint16_t>(q >> 48)]);
    }
    __attribute__((always_inline)) static inline int32_t sum4_canon_lr5_i8(const int8_t* base, uint64_t q) noexcept {
        return static_cast<int32_t>(base[canon_lr5(static_cast<uint16_t>(q))])
             + static_cast<int32_t>(base[canon_lr5(static_cast<uint16_t>(q >> 16))])
             + static_cast<int32_t>(base[canon_lr5(static_cast<uint16_t>(q >> 32))])
             + static_cast<int32_t>(base[canon_lr5(static_cast<uint16_t>(q >> 48))]);
    }
    __attribute__((always_inline)) static inline int32_t sum4_canon_f4lr3_i8(const int8_t* base, uint64_t q) noexcept {
        return static_cast<int32_t>(base[canon_f4lr3(static_cast<uint16_t>(q))])
             + static_cast<int32_t>(base[canon_f4lr3(static_cast<uint16_t>(q >> 16))])
             + static_cast<int32_t>(base[canon_f4lr3(static_cast<uint16_t>(q >> 32))])
             + static_cast<int32_t>(base[canon_f4lr3(static_cast<uint16_t>(q >> 48))]);
    }
    __attribute__((always_inline)) static inline int32_t sum4_canon_f2lr4_i8(const int8_t* base, uint64_t q) noexcept {
        return static_cast<int32_t>(base[canon_f2lr4(static_cast<uint16_t>(q))])
             + static_cast<int32_t>(base[canon_f2lr4(static_cast<uint16_t>(q >> 16))])
             + static_cast<int32_t>(base[canon_f2lr4(static_cast<uint16_t>(q >> 32))])
             + static_cast<int32_t>(base[canon_f2lr4(static_cast<uint16_t>(q >> 48))]);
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

    __attribute__((always_inline)) static inline int32_t v3_linear_q3_from_regs_8(
        const StageTableV3& tab,
        uint16x8_t v0, uint16x8_t v1, uint16x8_t v2, uint16x8_t v3,
        uint16x8_t v4, uint16x8_t v5, uint16x8_t v6, uint16x8_t v7,
        uint8_t disc_p,
        const StageMetaV3* meta = nullptr) noexcept {
        constexpr uintptr_t kS  = 59049u;
        constexpr uintptr_t k2S = 2u * kS;
        const int8_t*  p0  = tab.w_i8;
        const int8_t*  p1  = p0 + kS;
        const int16_t* w16 = tab.w_i16;

        auto pin_pair = [](uint64_t& a, uint64_t& b) noexcept {
#if defined(__aarch64__)
            __asm__("" : "+r"(a), "+r"(b));
#else
            (void)a; (void)b;
#endif
        };

        uint64_t ql = vgetq_lane_u64(vreinterpretq_u64_u16(v0), 0);
        uint64_t qh = vgetq_lane_u64(vreinterpretq_u64_u16(v0), 1);
        pin_pair(ql, qh);
        int32_t sum_a = sum4_same_type_i8(p0, ql) + sum4_same_type_i8(p1, qh);
        p0 += k2S; p1 += k2S; // T2, T3

        ql = vgetq_lane_u64(vreinterpretq_u64_u16(v1), 0);
        qh = vgetq_lane_u64(vreinterpretq_u64_u16(v1), 1);
        pin_pair(ql, qh);
        int32_t sum_b = sum4_same_type_i8(p0, ql);
        sum_a        += sum4_same_type_i8(p1, qh);
        p0 += k2S; p1 += k2S; // T4, T5

        ql = vgetq_lane_u64(vreinterpretq_u64_u16(v2), 0);
        qh = vgetq_lane_u64(vreinterpretq_u64_u16(v2), 1);
        pin_pair(ql, qh);
        sum_a += sum4_same_type_i8(p0, ql) + sum4_same_type_i8(p0, qh);
        p0 += k2S; // T6

        ql = vgetq_lane_u64(vreinterpretq_u64_u16(v3), 0);
        qh = vgetq_lane_u64(vreinterpretq_u64_u16(v3), 1);
        pin_pair(ql, qh);
        sum_b        += sum4_same_type_i8(p1, ql);
        int32_t sum_c = sum4_same_type_i8(p0, qh);
        p0 += k2S; p1 += k2S; // T8, T7

        ql = vgetq_lane_u64(vreinterpretq_u64_u16(v4), 0);
        qh = vgetq_lane_u64(vreinterpretq_u64_u16(v4), 1);
        pin_pair(ql, qh);
        sum_c += sum4_same_type_i8(p1, ql) + sum4_same_type_i8(p0, qh);
        p0 += k2S; p1 += k2S; // T10 (10*kS), T9 (9*kS)

        ql = vgetq_lane_u64(vreinterpretq_u64_u16(v5), 0);
        qh = vgetq_lane_u64(vreinterpretq_u64_u16(v5), 1);
        pin_pair(ql, qh);
        sum_c += sum4_same_type_i8(p1, ql);
        sum_c += static_cast<int32_t>(p0[static_cast<uint16_t>(qh)])
               + static_cast<int32_t>(p0[static_cast<uint16_t>(qh >> 16)]);
        p1 += k2S; // T14 (11*kS)
        p0 += k2S; // T15 (12*kS)

        uint64_t q7_0 = vgetq_lane_u64(vreinterpretq_u64_u16(v7), 0);
        uint64_t q7_1 = vgetq_lane_u64(vreinterpretq_u64_u16(v7), 1);
        pin_pair(q7_0, q7_1);
        sum_a += sum4_same_type_i8(p1, q7_0);
        sum_c += sum4_same_type_i8(p0, q7_1);

        uint64_t q6_0 = vgetq_lane_u64(vreinterpretq_u64_u16(v6), 0);
        uint64_t q6_1 = vgetq_lane_u64(vreinterpretq_u64_u16(v6), 1);
        pin_pair(q6_0, q6_1);
        const int32_t sum_i16 =
              static_cast<int32_t>(w16[kV3I16Off[11] + static_cast<uint16_t>(qh >> 32)])
            + static_cast<int32_t>(w16[kV3I16Off[11] + static_cast<uint16_t>(qh >> 48)])
            + sum4_same_type(w16 + kV3I16Off[12], q6_0)
            + sum4_same_type(w16 + kV3I16Off[13], q6_1);

        if (meta != nullptr) {
            return meta->linear_bias + sum_i16
                 + static_cast<int32_t>(static_cast<uint32_t>(sum_a) << meta->stage_shift_a)
                 + static_cast<int32_t>(static_cast<uint32_t>(sum_b) << meta->stage_shift_b)
                 + static_cast<int32_t>(static_cast<uint32_t>(sum_c) << meta->stage_shift_c)
                 + static_cast<int32_t>(meta->surplus[disc_p]);
        }
        return tab.linear_bias + sum_i16
             + static_cast<int32_t>(static_cast<uint32_t>(sum_a) << tab.stage_shift_a)
             + static_cast<int32_t>(static_cast<uint32_t>(sum_b) << tab.stage_shift_b)
             + static_cast<int32_t>(static_cast<uint32_t>(sum_c) << tab.stage_shift_c)
             + static_cast<int32_t>(tab.surplus[disc_p]);
    }

    template <typename TabT>
    static inline int32_t v3_linear_q3_from_regs(const TabT& tab,
                                                 const uint16x8_t v[kNumNeonRegs],
                                                 uint8_t disc_p,
                                                 const StageMetaV3* meta = nullptr) noexcept {
        (void)meta;
        const int8_t*  w8  = tab.w_i8;
        const int16_t* w16 = tab.w_i16;
        const uint64x2_t q0 = vreinterpretq_u64_u16(v[0]);
        const uint64x2_t q1 = vreinterpretq_u64_u16(v[1]);
        const uint64x2_t q2 = vreinterpretq_u64_u16(v[2]);
        const uint64x2_t q3 = vreinterpretq_u64_u16(v[3]);
        const uint64x2_t q4 = vreinterpretq_u64_u16(v[4]);

        if constexpr (PatternVer == 4) {
            // Group A: T0 (4), T1 (4), T2 (8) -> 16 insts
            const int32_t sum_i8_a =
                  sum4_same_type_i8(w8 + kV3I8Off[0], vgetq_lane_u64(q0, 0))
                + sum4_same_type_i8(w8 + kV3I8Off[1], vgetq_lane_u64(q0, 1))
                + sum4_same_type_i8(w8 + kV3I8Off[2], vgetq_lane_u64(q1, 0))
                + sum4_same_type_i8(w8 + kV3I8Off[2], vgetq_lane_u64(q1, 1));
            // Group B: T3 (4)
            const int32_t sum_i8_b = sum4_same_type_i8(w8 + kV3I8Off[3], vgetq_lane_u64(q2, 0));
            // Group C: T4 (4)
            const int32_t sum_i8_c = sum4_same_type_i8(w8 + kV3I8Off[4], vgetq_lane_u64(q2, 1));
            // int16: T5 (4), T6 (4), T7 (2), T8 (2), T9 (4) -> 16 insts
            const uint64_t q4_lo = vgetq_lane_u64(q4, 0);
            const int32_t sum_i16 =
                  sum4_same_type(w16 + kV3I16Off[5], vgetq_lane_u64(q3, 0))
                + sum4_same_type(w16 + kV3I16Off[6], vgetq_lane_u64(q3, 1))
                + sum4_split22(w16 + kV3I16Off[7], w16 + kV3I16Off[8], q4_lo)
                + sum4_same_type(w16 + kV3I16Off[9], vgetq_lane_u64(q4, 1));
            return tab.linear_bias + sum_i16
                 + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_a) << tab.stage_shift_a)
                 + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_b) << tab.stage_shift_b)
                 + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_c) << tab.stage_shift_c)
                 + static_cast<int32_t>(tab.surplus[disc_p]);
        } else {
            const uint64x2_t q5 = vreinterpretq_u64_u16(v[5]);
            const uint64x2_t q6 = vreinterpretq_u64_u16(v[6]);
            const uint64x2_t q7 = vreinterpretq_u64_u16(v[7]);

            const uint64_t q5_hi = vgetq_lane_u64(q5, 1);
            int32_t sum_i8_a = 0, s16_0 = 0, s16_1 = 0, s16_2 = 0, s16_3 = 0;
            if constexpr (CanonD4) {
                const int32_t s8_0 = sum4_canon_lr5_i8(w8 + kV3CanonI8Off[0],   vgetq_lane_u64(q0, 0))
                                   + sum4_canon_lr5_i8(w8 + kV3CanonI8Off[1],   vgetq_lane_u64(q0, 1));
                const int32_t s8_1 = sum4_canon_f4lr3_i8(w8 + kV3CanonI8Off[3], vgetq_lane_u64(q1, 1))
                                   + sum4_canon_lr5_i8(w8 + kV3CanonI8Off[14],  vgetq_lane_u64(q7, 0));
                const int32_t s8_2 = sum4_same_type_i8(w8 + kV3CanonI8Off[4],   vgetq_lane_u64(q2, 0))
                                   + sum4_same_type_i8(w8 + kV3CanonI8Off[4],   vgetq_lane_u64(q2, 1));
                sum_i8_a = s8_0 + s8_1 + s8_2;
                s16_0 = sum4_canon_f4lr3_i8(w8 + kV3CanonI8Off[2], vgetq_lane_u64(q1, 0))
                      + sum4_canon_f2lr4_i8(w8 + kV3CanonI8Off[5], vgetq_lane_u64(q3, 0));
                s16_1 = sum4_canon_f4lr3_i8(w8 + kV3CanonI8Off[6], vgetq_lane_u64(q3, 1))
                      + sum4_canon_lr5_i8(w8 + kV3CanonI8Off[7],   vgetq_lane_u64(q4, 0));
                s16_2 = sum4_canon_lr5_i8(w8 + kV3CanonI8Off[8],   vgetq_lane_u64(q4, 1))
                      + sum4_canon_lr5_i8(w8 + kV3CanonI8Off[9],   vgetq_lane_u64(q5, 0));
                s16_3 = sum4_canon_lr5_i8(w8 + kV3CanonI8Off[15],  vgetq_lane_u64(q7, 1))
                      + static_cast<int32_t>(w8[kV3CanonI8Off[10] + canon_lr5(static_cast<uint16_t>(q5_hi))])
                      + static_cast<int32_t>(w8[kV3CanonI8Off[10] + canon_lr5(static_cast<uint16_t>(q5_hi >> 16))]);
            } else {
                // Group A types: 0, 1, 3, 4 (8 insts), 14 -> shift << tab.stage_shift_a to Q3
                if constexpr (PatternVer == 3) {
                    return v3_linear_q3_from_regs_8(tab,
                        v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], disc_p, meta);
                }
                const int32_t s8_0 = sum4_same_type_i8(w8 + kV3I8Off[0],  vgetq_lane_u64(q0, 0))
                                   + sum4_same_type_i8(w8 + kV3I8Off[1],  vgetq_lane_u64(q0, 1));
                const int32_t s8_1 = sum4_same_type_i8(w8 + kV3I8Off[3],  vgetq_lane_u64(q1, 1))
                                   + sum4_same_type_i8(w8 + kV3I8Off[14], vgetq_lane_u64(q7, 0));
                const int32_t s8_2 = sum4_same_type_i8(w8 + kV3I8Off[4],  vgetq_lane_u64(q2, 0))
                                   + sum4_same_type_i8(w8 + kV3I8Off[4],  vgetq_lane_u64(q2, 1));
                sum_i8_a = s8_0 + s8_1 + s8_2;

                // Group B types: 2, 5 -> shift << tab.stage_shift_b to Q3
                // Group C types: 6, 7, 8, 9, 10 (2 insts), 15 -> shift << tab.stage_shift_c to Q3
                s16_0 = sum4_same_type_i8(w8 + kV3I8Off[2],  vgetq_lane_u64(q1, 0))
                      + sum4_same_type_i8(w8 + kV3I8Off[5],  vgetq_lane_u64(q3, 0));
                s16_1 = sum4_same_type_i8(w8 + kV3I8Off[6],  vgetq_lane_u64(q3, 1))
                      + sum4_same_type_i8(w8 + kV3I8Off[7],  vgetq_lane_u64(q4, 0));
                s16_2 = sum4_same_type_i8(w8 + kV3I8Off[8],  vgetq_lane_u64(q4, 1))
                      + sum4_same_type_i8(w8 + kV3I8Off[9],  vgetq_lane_u64(q5, 0));
                s16_3 = sum4_same_type_i8(w8 + kV3I8Off[15], vgetq_lane_u64(q7, 1))
                      + static_cast<int32_t>(w8[kV3I8Off[10] + static_cast<uint16_t>(q5_hi)])
                      + static_cast<int32_t>(w8[kV3I8Off[10] + static_cast<uint16_t>(q5_hi >> 16)]);
            }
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

    template <typename FmTable, typename V2Head,
              std::enable_if_t<sizeof(FmTable::fm_bias[0]) == 16 * sizeof(int16_t), int> = 0>
    static inline int32_t eval_folded_fm_q3_from_regs(const FmTable& fm,
                                                       int st,
                                                       const uint16x8_t v[kNumNeonRegs],
                                                       uint8_t disc_p,
                                                       uint8_t pmask,
                                                       uint8_t pot_idx,
                                                       uint8_t stab_idx,
                                                       const V2Head* v2 = nullptr) noexcept {
        if (fm.stage_enabled[st] == 0u) return 0;
        const int8_t *p0, *p1, *p2, *p3, *p4, *p5, *p6, *p7;
        const int8_t *p8, *p9, *p10, *p11, *p12, *p13, *p14, *p15;
        if constexpr (PatternVer == 4) {
            const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
            const uint64_t q0_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 1);
            const uint64_t q2_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[2]), 1);
            const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
            p0  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo))];
            p1  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 16))];
            p2  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 32))];
            p3  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 48))];
            p4  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi))];
            p5  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi >> 16))];
            p6  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi >> 32))];
            p7  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi >> 48))];
            p8  = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi))];
            p9  = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi >> 16))];
            p10 = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi >> 32))];
            p11 = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi >> 48))];
            p12 = fm.v_pat[3][static_cast<uint16_t>(q4_lo)];
            p13 = fm.v_pat[3][static_cast<uint16_t>(q4_lo >> 16)];
            p14 = fm.v_pat[4][static_cast<uint16_t>(q4_lo >> 32)];
            p15 = fm.v_pat[4][static_cast<uint16_t>(q4_lo >> 48)];
        } else {
            const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
            const uint64_t q1_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[1]), 1);
            const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
            const uint64_t q5_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[5]), 1);
            p0  = fm.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo))];
            p1  = fm.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 16))];
            p2  = fm.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 32))];
            p3  = fm.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 48))];
            p4  = fm.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi))];
            p5  = fm.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi >> 16))];
            p6  = fm.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi >> 32))];
            p7  = fm.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi >> 48))];
            p8  = fm.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo))];
            p9  = fm.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo >> 16))];
            p10 = fm.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo >> 32))];
            p11 = fm.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo >> 48))];
            p12 = fm.v_pat[3][fm_idx_lr5(static_cast<uint16_t>(q5_hi))];
            p13 = fm.v_pat[3][fm_idx_lr5(static_cast<uint16_t>(q5_hi >> 16))];
            p14 = fm.v_pat[4][static_cast<uint16_t>(q5_hi >> 32)];
            p15 = fm.v_pat[4][static_cast<uint16_t>(q5_hi >> 48)];
        }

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
        int32_t q3 = asr32<8>(dot + 128);
        if (v2 != nullptr && v2->enabled != 0u) {
            const auto& sv2 = v2->stages[st];
            const int16x8_t pw = vcombine_s16(
                vqrshrn_n_s32(vmull_s16(vget_low_s16(s_lo), vget_low_s16(s_hi)), 5),
                vqrshrn_n_s32(vmull_high_s16(s_lo, s_hi), 5));
            const int16x8_t gw     = vld1q_s16(sv2.gamma);
            const int16x8_t b_lo_w = vld1q_s16(sv2.beta);
            const int16x8_t b_hi_w = vld1q_s16(sv2.beta + 8);
            const int16x8_t s_lo4  = vshlq_n_s16(s_lo, 2);
            const int16x8_t s_hi4  = vshlq_n_s16(s_hi, 2);
            int32x4_t acc_v2 = vmull_s16(vget_low_s16(gw), vget_low_s16(pw));
            acc_v2 = vmlal_high_s16(acc_v2, gw, pw);
            acc_v2 = vmlal_s16(acc_v2, vget_low_s16(b_lo_w), vget_low_s16(s_lo4));
            acc_v2 = vmlal_high_s16(acc_v2, b_lo_w, s_lo4);
            acc_v2 = vmlal_s16(acc_v2, vget_low_s16(b_hi_w), vget_low_s16(s_hi4));
            acc_v2 = vmlal_high_s16(acc_v2, b_hi_w, s_hi4);
            q3 += asr32<8>(vaddvq_s32(acc_v2) + 128);
        }
        return q3;
    }

    template <typename FmTable, typename V2Head,
              std::enable_if_t<sizeof(FmTable::fm_bias[0]) == 8 * sizeof(int16_t), int> = 0>
    static inline int32_t eval_folded_fm_q3_from_regs(const FmTable& fm,
                                                       int st,
                                                       const uint16x8_t v[kNumNeonRegs],
                                                       uint8_t disc_p,
                                                       uint8_t pmask,
                                                       uint8_t pot_idx,
                                                       uint8_t stab_idx,
                                                       const V2Head* v2 = nullptr) noexcept {
        if (fm.stage_enabled[st] == 0u) return 0;
        const int8_t *p0, *p1, *p2, *p3, *p4, *p5, *p6, *p7;
        const int8_t *p8, *p9, *p10, *p11, *p12, *p13, *p14, *p15;
        if constexpr (PatternVer == 4) {
            const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
            const uint64_t q0_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 1);
            const uint64_t q2_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[2]), 1);
            const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
            p0  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo))];
            p1  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 16))];
            p2  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 32))];
            p3  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 48))];
            p4  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi))];
            p5  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi >> 16))];
            p6  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi >> 32))];
            p7  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi >> 48))];
            p8  = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi))];
            p9  = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi >> 16))];
            p10 = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi >> 32))];
            p11 = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi >> 48))];
            p12 = fm.v_pat[3][static_cast<uint16_t>(q4_lo)];
            p13 = fm.v_pat[3][static_cast<uint16_t>(q4_lo >> 16)];
            p14 = fm.v_pat[4][static_cast<uint16_t>(q4_lo >> 32)];
            p15 = fm.v_pat[4][static_cast<uint16_t>(q4_lo >> 48)];
        } else {
            const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
            const uint64_t q1_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[1]), 1);
            const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
            const uint64_t q5_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[5]), 1);
            p0  = fm.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo))];
            p1  = fm.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 16))];
            p2  = fm.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 32))];
            p3  = fm.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 48))];
            p4  = fm.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi))];
            p5  = fm.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi >> 16))];
            p6  = fm.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi >> 32))];
            p7  = fm.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi >> 48))];
            p8  = fm.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo))];
            p9  = fm.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo >> 16))];
            p10 = fm.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo >> 32))];
            p11 = fm.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo >> 48))];
            p12 = fm.v_pat[3][fm_idx_lr5(static_cast<uint16_t>(q5_hi))];
            p13 = fm.v_pat[3][fm_idx_lr5(static_cast<uint16_t>(q5_hi >> 16))];
            p14 = fm.v_pat[4][static_cast<uint16_t>(q5_hi >> 32)];
            p15 = fm.v_pat[4][static_cast<uint16_t>(q5_hi >> 48)];
        }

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
        int32_t q3 = asr32<8>(vaddvq_s32(acc) + 128);
        if (v2 != nullptr && v2->enabled != 0u) {
            const auto& sv2 = v2->stages[st];
            const int16x4_t pw = vqrshrn_n_s32(vmull_s16(vget_low_s16(s), vget_high_s16(s)), 5);
            const int16x4_t gw = vld1_s16(sv2.gamma);
            const int16x8_t bw = vld1q_s16(sv2.beta);
            const int16x8_t s4 = vshlq_n_s16(s, 2);
            int32x4_t acc_v2 = vmull_s16(gw, pw);
            acc_v2 = vmlal_s16(acc_v2, vget_low_s16(bw), vget_low_s16(s4));
            acc_v2 = vmlal_high_s16(acc_v2, bw, s4);
            q3 += asr32<8>(vaddvq_s32(acc_v2) + 128);
        }
        return q3;
    }

    template <bool CenterFirst = false>
    __attribute__((noinline))
    static int32_t eval_ds32_pure_q3_from_regs(const DualScreluTable32& ds,
                                               int st,
                                               uint64x2_t q0,
                                               uint64x2_t q1,
                                               uint64x2_t q4,
                                               uint64x2_t q5,
                                               uint8_t disc_p,
                                               uint8_t pmask,
                                               uint8_t pot_idx,
                                               uint8_t stab_idx) noexcept {
        const auto& sd = ds.stages[st];
        const uint16x8_t x0 = vcombine_u16(vget_low_u16(vreinterpretq_u16_u64(q0)),
                                           vget_high_u16(vreinterpretq_u16_u64(q1)));
        const uint16x8_t x1 = vcombine_u16(vget_low_u16(vreinterpretq_u16_u64(q4)),
                                           vget_high_u16(vreinterpretq_u16_u64(q5)));
        const uint16x8_t c20457 = vdupq_n_u16(20457u);
        const uint16x8_t c6561  = vdupq_n_u16(6561u);
        uint16x8_t m0;
        if constexpr (CenterFirst) {
            const uint16x8_t c58255 = vdupq_n_u16(58255u);
            const uint32x4_t d0_lo = vmull_u16(vget_low_u16(x0), vget_low_u16(c58255));
            const uint32x4_t d0_hi = vmull_high_u16(x0, c58255);
            m0 = vcombine_u16(vmovn_u32(vshrq_n_u32(d0_lo, 19)),
                              vmovn_u32(vshrq_n_u32(d0_hi, 19)));
        } else {
            const uint32x4_t p0_lo = vmull_u16(vget_low_u16(x0), vget_low_u16(c20457));
            const uint32x4_t p0_hi = vmull_high_u16(x0, c20457);
            m0 = vmlsq_u16(x0, vcombine_u16(vmovn_u32(vshrq_n_u32(p0_lo, 27)),
                                            vmovn_u32(vshrq_n_u32(p0_hi, 27))), c6561);
        }
        const uint32x4_t p1_lo = vmull_u16(vget_low_u16(x1), vget_low_u16(c20457));
        const uint32x4_t p1_hi = vmull_high_u16(x1, c20457);
        const uint16x8_t m1 = vmlsq_u16(x1, vcombine_u16(vmovn_u32(vshrq_n_u32(p1_lo, 27)),
                                                         vmovn_u32(vshrq_n_u32(p1_hi, 27))), c6561);
        const uint64_t i0 = vgetq_lane_u64(vreinterpretq_u64_u16(m0), 0);
        const uint64_t i1 = vgetq_lane_u64(vreinterpretq_u64_u16(m0), 1);
        const uint64_t i2 = vgetq_lane_u64(vreinterpretq_u64_u16(m1), 0);
        const uint64_t i3 = vgetq_lane_u64(vreinterpretq_u64_u16(m1), 1);

        auto init_pair32 = [](const int8_t* px, const int8_t* py,
                              int16x8_t& l0, int16x8_t& h0,
                              int16x8_t& l1, int16x8_t& h1) noexcept {
            const int8x16_t vx0 = vld1q_s8(px);
            const int8x16_t vy0 = vld1q_s8(py);
            const int8x16_t vx1 = vld1q_s8(px + 16);
            const int8x16_t vy1 = vld1q_s8(py + 16);
            l0 = vaddl_s8(vget_low_s8(vx0), vget_low_s8(vy0));
            h0 = vaddl_high_s8(vx0, vy0);
            l1 = vaddl_s8(vget_low_s8(vx1), vget_low_s8(vy1));
            h1 = vaddl_high_s8(vx1, vy1);
        };
        auto add_pair32 = [](const int8_t* px, const int8_t* py,
                             int16x8_t& l0, int16x8_t& h0,
                             int16x8_t& l1, int16x8_t& h1) noexcept {
            const int8x16_t vx0 = vld1q_s8(px);
            const int8x16_t vy0 = vld1q_s8(py);
            const int8x16_t vx1 = vld1q_s8(px + 16);
            const int8x16_t vy1 = vld1q_s8(py + 16);
            l0 = vaddq_s16(l0, vaddl_s8(vget_low_s8(vx0), vget_low_s8(vy0)));
            h0 = vaddq_s16(h0, vaddl_high_s8(vx0, vy0));
            l1 = vaddq_s16(l1, vaddl_s8(vget_low_s8(vx1), vget_low_s8(vy1)));
            h1 = vaddq_s16(h1, vaddl_high_s8(vx1, vy1));
        };
        int16x8_t a0_lo, a0_hi, a1_lo, a1_hi;
        int16x8_t b0_lo, b0_hi, b1_lo, b1_hi;
        int16x8_t c0_lo, c0_hi, c1_lo, c1_hi;
        int16x8_t d0_lo, d0_hi, d1_lo, d1_hi;
        init_pair32(ds.v_pat[0][static_cast<uint16_t>(i0)],
                    ds.v_pat[0][static_cast<uint16_t>(i0 >> 16)], a0_lo, a0_hi, a1_lo, a1_hi);
        init_pair32(ds.v_pat[0][static_cast<uint16_t>(i0 >> 32)],
                    ds.v_pat[0][static_cast<uint16_t>(i0 >> 48)], b0_lo, b0_hi, b1_lo, b1_hi);
        init_pair32(ds.v_pat[1][static_cast<uint16_t>(i1)],
                    ds.v_pat[1][static_cast<uint16_t>(i1 >> 16)], c0_lo, c0_hi, c1_lo, c1_hi);
        init_pair32(ds.v_pat[1][static_cast<uint16_t>(i1 >> 32)],
                    ds.v_pat[1][static_cast<uint16_t>(i1 >> 48)], d0_lo, d0_hi, d1_lo, d1_hi);
        add_pair32(ds.v_pat[2][static_cast<uint16_t>(i2)],
                   ds.v_pat[2][static_cast<uint16_t>(i2 >> 16)], a0_lo, a0_hi, a1_lo, a1_hi);
        add_pair32(ds.v_pat[2][static_cast<uint16_t>(i2 >> 32)],
                   ds.v_pat[2][static_cast<uint16_t>(i2 >> 48)], b0_lo, b0_hi, b1_lo, b1_hi);
        add_pair32(ds.v_pat[3][static_cast<uint16_t>(i3)],
                   ds.v_pat[3][static_cast<uint16_t>(i3 >> 16)], c0_lo, c0_hi, c1_lo, c1_hi);
        add_pair32(ds.v_pat[4][static_cast<uint16_t>(i3 >> 32)],
                   ds.v_pat[4][static_cast<uint16_t>(i3 >> 48)], d0_lo, d0_hi, d1_lo, d1_hi);
        add_pair32(ds.v_surplus[disc_p], ds.v_parity[pmask],   a0_lo, a0_hi, a1_lo, a1_hi);
        add_pair32(ds.v_potmob[pot_idx], ds.v_estab[stab_idx], b0_lo, b0_hi, b1_lo, b1_hi);
        a0_lo = vaddq_s16(a0_lo, c0_lo); a0_hi = vaddq_s16(a0_hi, c0_hi);
        a1_lo = vaddq_s16(a1_lo, c1_lo); a1_hi = vaddq_s16(a1_hi, c1_hi);
        b0_lo = vaddq_s16(b0_lo, d0_lo); b0_hi = vaddq_s16(b0_hi, d0_hi);
        b1_lo = vaddq_s16(b1_lo, d1_lo); b1_hi = vaddq_s16(b1_hi, d1_hi);

        const int16x8_t vmin  = vdupq_n_s16(-1024);
        const int16x8_t vmax  = vdupq_n_s16(1024);
        const int16x8_t vzero = vdupq_n_s16(0);

        auto half_dot = [&](int16x8_t a_lo, int16x8_t b_lo,
                            int16x8_t a_hi, int16x8_t b_hi, int off) noexcept -> int32x4_t {
            int16x8_t s_lo = vaddq_s16(vaddq_s16(a_lo, b_lo), vld1q_s16(sd.bias + off));
            int16x8_t s_hi = vaddq_s16(vaddq_s16(a_hi, b_hi), vld1q_s16(sd.bias + off + 8));
            s_lo = vminq_s16(vmaxq_s16(s_lo, vmin), vmax);
            s_hi = vminq_s16(vmaxq_s16(s_hi, vmin), vmax);
            const int16x8_t sq_lo = vqrshrn_high_n_s32(
                vqrshrn_n_s32(vmull_s16(vget_low_s16(s_lo), vget_low_s16(s_lo)), 5),
                vmull_high_s16(s_lo, s_lo), 5);
            const int16x8_t sq_hi = vqrshrn_high_n_s32(
                vqrshrn_n_s32(vmull_s16(vget_low_s16(s_hi), vget_low_s16(s_hi)), 5),
                vmull_high_s16(s_hi, s_hi), 5);
            const int16x8_t w_lo_e = vbslq_s16(vcgeq_s16(s_lo, vzero),
                                               vld1q_s16(sd.w_pos + off), vld1q_s16(sd.w_neg + off));
            const int16x8_t w_hi_e = vbslq_s16(vcgeq_s16(s_hi, vzero),
                                               vld1q_s16(sd.w_pos + off + 8), vld1q_s16(sd.w_neg + off + 8));
            int32x4_t acc = vmlal_s16(vmull_s16(vget_low_s16(w_lo_e), vget_low_s16(sq_lo)),
                                      vget_low_s16(w_hi_e), vget_low_s16(sq_hi));
            acc = vmlal_high_s16(acc, w_lo_e, sq_lo);
            acc = vmlal_high_s16(acc, w_hi_e, sq_hi);
            return acc;
        };
        const int32x4_t acc0 = half_dot(a0_lo, b0_lo, a0_hi, b0_hi, 0);
        const int32x4_t acc1 = half_dot(a1_lo, b1_lo, a1_hi, b1_hi, 16);
        const int64x2_t sum64 = vpadalq_s32(vpaddlq_s32(acc0), acc1);
        const int64_t dot = vaddvq_s64(sum64);
        return asr64_8(dot + 128);
    }

    template <typename DsTable, typename PatExtT = DualScreluPatExt32, typename L2HeadT = DualScreluL2Head>
    static inline int32_t eval_dual_screlu_q3_from_regs(const DsTable& ds,
                                                        int st,
                                                        const uint16x8_t v[kNumNeonRegs],
                                                        uint8_t disc_p,
                                                        uint8_t pmask,
                                                        uint8_t pot_idx,
                                                        uint8_t stab_idx,
                                                        uint8_t my_mob = 0u,
                                                        uint8_t opp_mob = 0u,
                                                        const PatExtT* pat_ext = nullptr,
                                                        const L2HeadT* l2_head = nullptr) noexcept {
        if (ds.stage_enabled[st] == 0u) return 0;
        const auto& sd = ds.stages[st];
        const int8_t *p0, *p1, *p2, *p3, *p4, *p5, *p6, *p7;
        const int8_t *p8, *p9, *p10, *p11, *p12, *p13, *p14, *p15;
        if constexpr (PatternVer == 4) {
            const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
            const uint64_t q0_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 1);
            const uint64_t q2_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[2]), 1);
            const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
            p0  = ds.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo))];
            p1  = ds.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 16))];
            p2  = ds.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 32))];
            p3  = ds.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 48))];
            p4  = ds.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi))];
            p5  = ds.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi >> 16))];
            p6  = ds.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi >> 32))];
            p7  = ds.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi >> 48))];
            p8  = ds.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi))];
            p9  = ds.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi >> 16))];
            p10 = ds.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi >> 32))];
            p11 = ds.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi >> 48))];
            p12 = ds.v_pat[3][static_cast<uint16_t>(q4_lo)];
            p13 = ds.v_pat[3][static_cast<uint16_t>(q4_lo >> 16)];
            p14 = ds.v_pat[4][static_cast<uint16_t>(q4_lo >> 32)];
            p15 = ds.v_pat[4][static_cast<uint16_t>(q4_lo >> 48)];
        } else {
            const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
            const uint64_t q1_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[1]), 1);
            const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
            const uint64_t q5_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[5]), 1);
            p0  = ds.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo))];
            p1  = ds.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 16))];
            p2  = ds.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 32))];
            p3  = ds.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 48))];
            p4  = ds.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi))];
            p5  = ds.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi >> 16))];
            p6  = ds.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi >> 32))];
            p7  = ds.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi >> 48))];
            p8  = ds.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo))];
            p9  = ds.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo >> 16))];
            p10 = ds.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo >> 32))];
            p11 = ds.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo >> 48))];
            p12 = ds.v_pat[3][fm_idx_lr5(static_cast<uint16_t>(q5_hi))];
            p13 = ds.v_pat[3][fm_idx_lr5(static_cast<uint16_t>(q5_hi >> 16))];
            p14 = ds.v_pat[4][static_cast<uint16_t>(q5_hi >> 32)];
            p15 = ds.v_pat[4][static_cast<uint16_t>(q5_hi >> 48)];
        }

        __builtin_prefetch(p8,  0, 1);
        __builtin_prefetch(p9,  0, 1);
        __builtin_prefetch(p10, 0, 1);
        __builtin_prefetch(p11, 0, 1);
        __builtin_prefetch(p12, 0, 1);
        __builtin_prefetch(p13, 0, 1);
        __builtin_prefetch(p14, 0, 1);
        __builtin_prefetch(p15, 0, 1);

        static constexpr int kRank = DsTable::kRank;
        int32_t out = 0;
        if constexpr (kRank == 16) {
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
            add_pair(ds.v_surplus[disc_p], ds.v_parity[pmask],   a_lo, a_hi);
            add_pair(ds.v_potmob[pot_idx], ds.v_estab[stab_idx], b_lo, b_hi);
            if (ds.use_exact_mob != 0u) {
                add_pair(ds.v_mymob[my_mob], ds.v_oppmob[opp_mob], a_lo, a_hi);
            }

            int16x8_t s_lo = vaddq_s16(vaddq_s16(a_lo, b_lo), vld1q_s16(sd.bias));
            int16x8_t s_hi = vaddq_s16(vaddq_s16(a_hi, b_hi), vld1q_s16(sd.bias + 8));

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

            const int16x8_t vzero  = vdupq_n_s16(0);
            const int16x8_t w_lo_e = vbslq_s16(vcgeq_s16(s_lo, vzero), vld1q_s16(sd.w_pos),     vld1q_s16(sd.w_neg));
            const int16x8_t w_hi_e = vbslq_s16(vcgeq_s16(s_hi, vzero), vld1q_s16(sd.w_pos + 8), vld1q_s16(sd.w_neg + 8));
            int32x4_t acc = vmlal_s16(vmull_s16(vget_low_s16(w_lo_e), vget_low_s16(sq_lo)),
                                      vget_low_s16(w_hi_e), vget_low_s16(sq_hi));
            acc = vmlal_high_s16(acc, w_lo_e, sq_lo);
            acc = vmlal_high_s16(acc, w_hi_e, sq_hi);
            (void)pat_ext;
            (void)l2_head;
            out = asr32<8>(vaddvq_s32(acc) + 128);
        } else {
            static_assert(kRank == 32, "eval_dual_screlu_q3_from_regs supports Rank 16 or 32");
            int16x8_t a0_lo = vdupq_n_s16(0), a0_hi = vdupq_n_s16(0);
            int16x8_t b0_lo = vdupq_n_s16(0), b0_hi = vdupq_n_s16(0);
            int16x8_t a1_lo = vdupq_n_s16(0), a1_hi = vdupq_n_s16(0);
            int16x8_t b1_lo = vdupq_n_s16(0), b1_hi = vdupq_n_s16(0);
            auto add_pair32 = [&](const int8_t* px, const int8_t* py,
                                  int16x8_t& l0, int16x8_t& h0,
                                  int16x8_t& l1, int16x8_t& h1) noexcept {
                const int8x16_t vx0 = vld1q_s8(px);
                const int8x16_t vy0 = vld1q_s8(py);
                const int8x16_t vx1 = vld1q_s8(px + 16);
                const int8x16_t vy1 = vld1q_s8(py + 16);
                l0 = vaddq_s16(l0, vaddl_s8(vget_low_s8(vx0), vget_low_s8(vy0)));
                h0 = vaddq_s16(h0, vaddl_high_s8(vx0, vy0));
                l1 = vaddq_s16(l1, vaddl_s8(vget_low_s8(vx1), vget_low_s8(vy1)));
                h1 = vaddq_s16(h1, vaddl_high_s8(vx1, vy1));
            };
            add_pair32(p0,  p1,  a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(p2,  p3,  b0_lo, b0_hi, b1_lo, b1_hi);
            add_pair32(p4,  p5,  a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(p6,  p7,  b0_lo, b0_hi, b1_lo, b1_hi);
            add_pair32(p8,  p9,  a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(p10, p11, b0_lo, b0_hi, b1_lo, b1_hi);
            add_pair32(p12, p13, a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(p14, p15, b0_lo, b0_hi, b1_lo, b1_hi);
            if constexpr (PatternVer == 3) {
                if (pat_ext != nullptr && pat_ext->enabled != 0u) {
                    const uint64_t q4_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 1);
                    const uint64_t q5_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[5]), 0);
                    const uint64_t q6_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[6]), 1);
                    const int8_t* e0  = pat_ext->v_pat_ext[0][fm_idx_lr5(static_cast<uint16_t>(q4_hi))];
                    const int8_t* e1  = pat_ext->v_pat_ext[0][fm_idx_lr5(static_cast<uint16_t>(q4_hi >> 16))];
                    const int8_t* e2  = pat_ext->v_pat_ext[0][fm_idx_lr5(static_cast<uint16_t>(q4_hi >> 32))];
                    const int8_t* e3  = pat_ext->v_pat_ext[0][fm_idx_lr5(static_cast<uint16_t>(q4_hi >> 48))];
                    const int8_t* e4  = pat_ext->v_pat_ext[1][fm_idx_lr5(static_cast<uint16_t>(q5_lo))];
                    const int8_t* e5  = pat_ext->v_pat_ext[1][fm_idx_lr5(static_cast<uint16_t>(q5_lo >> 16))];
                    const int8_t* e6  = pat_ext->v_pat_ext[1][fm_idx_lr5(static_cast<uint16_t>(q5_lo >> 32))];
                    const int8_t* e7  = pat_ext->v_pat_ext[1][fm_idx_lr5(static_cast<uint16_t>(q5_lo >> 48))];
                    const int8_t* e8  = pat_ext->v_pat_ext[2][static_cast<uint16_t>(q6_hi)];
                    const int8_t* e9  = pat_ext->v_pat_ext[2][static_cast<uint16_t>(q6_hi >> 16)];
                    const int8_t* e10 = pat_ext->v_pat_ext[2][static_cast<uint16_t>(q6_hi >> 32)];
                    const int8_t* e11 = pat_ext->v_pat_ext[2][static_cast<uint16_t>(q6_hi >> 48)];
                    __builtin_prefetch(e4,  0, 1); __builtin_prefetch(e5,  0, 1);
                    __builtin_prefetch(e6,  0, 1); __builtin_prefetch(e7,  0, 1);
                    __builtin_prefetch(e8,  0, 1); __builtin_prefetch(e9,  0, 1);
                    __builtin_prefetch(e10, 0, 1); __builtin_prefetch(e11, 0, 1);
                    add_pair32(e0,  e1,  a0_lo, a0_hi, a1_lo, a1_hi);
                    add_pair32(e2,  e3,  b0_lo, b0_hi, b1_lo, b1_hi);
                    add_pair32(e4,  e5,  a0_lo, a0_hi, a1_lo, a1_hi);
                    add_pair32(e6,  e7,  b0_lo, b0_hi, b1_lo, b1_hi);
                    add_pair32(e8,  e9,  a0_lo, a0_hi, a1_lo, a1_hi);
                    add_pair32(e10, e11, b0_lo, b0_hi, b1_lo, b1_hi);
                }
            } else {
                (void)pat_ext;
            }
            add_pair32(ds.v_surplus[disc_p], ds.v_parity[pmask],   a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(ds.v_potmob[pot_idx], ds.v_estab[stab_idx], b0_lo, b0_hi, b1_lo, b1_hi);
            if (ds.use_exact_mob != 0u) {
                add_pair32(ds.v_mymob[my_mob], ds.v_oppmob[opp_mob], a0_lo, a0_hi, a1_lo, a1_hi);
            }

            const int16x8_t vmin  = vdupq_n_s16(-1024);
            const int16x8_t vmax  = vdupq_n_s16(1024);
            const int16x8_t vzero = vdupq_n_s16(0);

            int8x16_t u0 = vdupq_n_s8(0), u1 = vdupq_n_s8(0), u2 = vdupq_n_s8(0), u3 = vdupq_n_s8(0);
            const bool use_l2 = (l2_head != nullptr) && (l2_head->enabled != 0u) && (l2_head->stage_enabled[st] != 0u);

            auto half_dot = [&](int16x8_t a_lo, int16x8_t b_lo,
                                int16x8_t a_hi, int16x8_t b_hi, int off,
                                int8x16_t& out_pos, int8x16_t& out_neg) noexcept -> int32_t {
                int16x8_t s_lo = vaddq_s16(vaddq_s16(a_lo, b_lo), vld1q_s16(sd.bias + off));
                int16x8_t s_hi = vaddq_s16(vaddq_s16(a_hi, b_hi), vld1q_s16(sd.bias + off + 8));
                s_lo = vminq_s16(vmaxq_s16(s_lo, vmin), vmax);
                s_hi = vminq_s16(vmaxq_s16(s_hi, vmin), vmax);
                const int16x8_t sq_lo = vcombine_s16(
                    vqrshrn_n_s32(vmull_s16(vget_low_s16(s_lo), vget_low_s16(s_lo)), 5),
                    vqrshrn_n_s32(vmull_high_s16(s_lo, s_lo), 5));
                const int16x8_t sq_hi = vcombine_s16(
                    vqrshrn_n_s32(vmull_s16(vget_low_s16(s_hi), vget_low_s16(s_hi)), 5),
                    vqrshrn_n_s32(vmull_high_s16(s_hi, s_hi), 5));
                if (use_l2) {
                    const int8x8_t u_lo = vqrshrn_n_s16(sq_lo, 8);
                    const int8x8_t u_hi = vqrshrn_n_s16(sq_hi, 8);
                    const int8x16_t u_all = vcombine_s8(u_lo, u_hi);
                    const int8x16_t m_pos = vreinterpretq_s8_u8(vcombine_u8(
                        vmovn_u16(vcgtq_s16(s_lo, vzero)), vmovn_u16(vcgtq_s16(s_hi, vzero))));
                    const int8x16_t m_neg = vreinterpretq_s8_u8(vcombine_u8(
                        vmovn_u16(vcltq_s16(s_lo, vzero)), vmovn_u16(vcltq_s16(s_hi, vzero))));
                    out_pos = vandq_s8(u_all, m_pos);
                    out_neg = vandq_s8(u_all, m_neg);
                }
                const int16x8_t w_lo_e = vbslq_s16(vcgeq_s16(s_lo, vzero),
                                                   vld1q_s16(sd.w_pos + off), vld1q_s16(sd.w_neg + off));
                const int16x8_t w_hi_e = vbslq_s16(vcgeq_s16(s_hi, vzero),
                                                   vld1q_s16(sd.w_pos + off + 8), vld1q_s16(sd.w_neg + off + 8));
                int32x4_t acc = vmlal_s16(vmull_s16(vget_low_s16(w_lo_e), vget_low_s16(sq_lo)),
                                          vget_low_s16(w_hi_e), vget_low_s16(sq_hi));
                acc = vmlal_high_s16(acc, w_lo_e, sq_lo);
                acc = vmlal_high_s16(acc, w_hi_e, sq_hi);
                return vaddvq_s32(acc);
            };
            const int64_t dot = static_cast<int64_t>(half_dot(a0_lo, b0_lo, a0_hi, b0_hi, 0,  u0, u2))
                              + static_cast<int64_t>(half_dot(a1_lo, b1_lo, a1_hi, b1_hi, 16, u1, u3));
            out = asr64_8(dot + 128);
            if (use_l2) {
                const auto& sd2 = l2_head->stages[st];
                int32_t dot2 = 0;
                for (int j = 0; j < kDsL2Dim; j += 4) {
#if defined(__ARM_FEATURE_DOTPROD)
                    auto row_dot = [&](int r) noexcept -> int32x4_t {
                        const int8_t* wr = sd2.w1[r];
                        int32x4_t acc = vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr),      u0);
                        acc           = vdotq_s32(acc,            vld1q_s8(wr + 16), u1);
                        acc           = vdotq_s32(acc,            vld1q_s8(wr + 32), u2);
                        acc           = vdotq_s32(acc,            vld1q_s8(wr + 48), u3);
                        return acc;
                    };
#else
                    auto row_dot = [&](int r) noexcept -> int32x4_t {
                        const int8_t* wr = sd2.w1[r];
                        auto dot16 = [](int8x16_t wv, int8x16_t uv) noexcept -> int32x4_t {
                            const int16x8_t p_lo = vmull_s8(vget_low_s8(wv), vget_low_s8(uv));
                            const int16x8_t p_hi = vmull_high_s8(wv, uv);
                            return vpadalq_s16(vpaddlq_s16(p_lo), p_hi);
                        };
                        int32x4_t acc = dot16(vld1q_s8(wr),      u0);
                        acc = vaddq_s32(acc, dot16(vld1q_s8(wr + 16), u1));
                        acc = vaddq_s32(acc, dot16(vld1q_s8(wr + 32), u2));
                        acc = vaddq_s32(acc, dot16(vld1q_s8(wr + 48), u3));
                        return acc;
                    };
#endif
                    const int32x4_t r0 = row_dot(j + 0);
                    const int32x4_t r1 = row_dot(j + 1);
                    const int32x4_t r2 = row_dot(j + 2);
                    const int32x4_t r3 = row_dot(j + 3);
                    const int32x4_t acc4 = vpaddq_s32(vpaddq_s32(r0, r1), vpaddq_s32(r2, r3));
                    int32_t acc_arr[4];
                    vst1q_s32(acc_arr, acc4);
                    for (int k = 0; k < 4; ++k) {
                        const int jj = j + k;
                        const int32_t z2_q6 = asr32<7>(acc_arr[k] + 64) + static_cast<int32_t>(sd2.b1[jj]);
                        const int32_t c2_q6 = std::clamp<int32_t>(z2_q6, 0, 256);
                        const int32_t a2_q8 = (c2_q6 * c2_q6 + 8) >> 4;
                        dot2 += static_cast<int32_t>(sd2.w2[jj]) * a2_q8;
                    }
                }
                out += asr32<8>(dot2 + 128);
            }
        }
        if (ds.use_exact_mob != 0u) {
            const int mdiff = 32 + static_cast<int>(my_mob) - static_cast<int>(opp_mob);
            out += static_cast<int32_t>(sd.lin_mymob[my_mob])
                 + static_cast<int32_t>(sd.lin_oppmob[opp_mob])
                 + static_cast<int32_t>(sd.lin_mob_diff[mdiff]);
        }
        return out;
    }

    inline int16_t eval_linear_from_regs(int ply, const uint16x8_t v[kNumNeonRegs], uint8_t disc_p) const noexcept {
        const int st_id = stage_idx(ply);
        const auto& tab = active_stage(st_id);
        if constexpr (PatternVer >= 3) {
            const StageMetaV3* mp = (PatternVer == 3 && !CanonD4)
                ? &stage_meta_v3_[static_cast<size_t>(st_id)]
                : nullptr;
            const int32_t total_q3 = v3_linear_q3_from_regs(tab, v, disc_p, mp);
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

    __attribute__((noinline))
    int16_t eval_score_from_regs_slow(int ply, const uint16x8_t v[kNumNeonRegs],
                                      uint8_t disc_p, uint8_t disc_o,
                                      uint64_t P, uint64_t O,
                                      uint8_t pmask,
                                      uint64_t pre_my_moves) const noexcept {
        const int st_id = stage_idx(ply);
        const auto& tab = active_stage(st_id);
        if constexpr (PatternVer >= 3) {
            const bool use_ds   = use_nl_head_ && weights_->has_dual_screlu();
            const bool use_fm8  = use_nl_head_ && !use_ds && weights_->has_folded_fm8();
            const bool use_fm16 = use_nl_head_ && !use_ds && !use_fm8 && weights_->has_folded_fm16();
            const bool use_fm   = use_ds || use_fm8 || use_fm16;
            int32_t total_q3 = 0;
            if constexpr (kHasQuadBilinear) {
                total_q3 = (use_nl_head_ && !use_fm && tab.qb_enabled)
                    ? v3_linear_and_qb_q3_from_regs(tab, v, pmask, disc_p, disc_o)
                    : v3_linear_q3_from_regs(tab, v, disc_p);
            } else {
                (void)disc_o;
                total_q3 = v3_linear_q3_from_regs(tab, v, disc_p);
            }
            if (use_fm) {
                const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
                if (use_ds) {
                    auto pref_ds = [&](const auto& ds) noexcept {
                        __builtin_prefetch(ds.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo))], 0, 1);
                        __builtin_prefetch(ds.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 16))], 0, 1);
                        __builtin_prefetch(ds.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 32))], 0, 1);
                        __builtin_prefetch(ds.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 48))], 0, 1);
                    };
                    if (weights_->has_dual_screlu32()) pref_ds(weights_->ds_table32[0]);
                    else                               pref_ds(weights_->ds_table[0]);
                } else if (use_fm8) {
                    const auto& fm8 = weights_->fm_table8[0];
                    __builtin_prefetch(fm8.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo))], 0, 1);
                    __builtin_prefetch(fm8.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 16))], 0, 1);
                    __builtin_prefetch(fm8.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 32))], 0, 1);
                    __builtin_prefetch(fm8.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 48))], 0, 1);
                } else {
                    const auto& fm16 = weights_->fm_table[0];
                    __builtin_prefetch(fm16.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo))], 0, 1);
                    __builtin_prefetch(fm16.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 16))], 0, 1);
                    __builtin_prefetch(fm16.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 32))], 0, 1);
                    __builtin_prefetch(fm16.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 48))], 0, 1);
                }
            }
            uint8_t pot_idx = 32u, stab_idx = 16u;
            compute_pot_and_estab_idx_neon(P, O, pot_idx, stab_idx);
            total_q3 += static_cast<int32_t>(tab.parity_lut[pmask])
                      + static_cast<int32_t>(tab.potmob_diff[pot_idx])
                      + static_cast<int32_t>(tab.edge_stab_diff[stab_idx]);
            if (use_ds) {
                auto run_ds = [&](const auto& ds) noexcept -> int32_t {
                    uint8_t my_mob = 0u, opp_mob = 0u;
                    if (ds.use_exact_mob != 0u) {
                        const uint64_t my_mv = (pre_my_moves != ~0ULL) ? pre_my_moves : bb::get_moves(P, O);
                        my_mob  = mob_idx(my_mv);
                        opp_mob = mob_idx(bb::get_moves(O, P));
                    }
                    return eval_dual_screlu_q3_from_regs(
                        ds, st_id, v, disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob,
                        weights_->ds_pat_ext_ptr(), weights_->ds_l2_ptr());
                };
                total_q3 += weights_->has_dual_screlu32()
                    ? run_ds(weights_->ds_table32[0])
                    : run_ds(weights_->ds_table[0]);
            } else if (use_fm8) {
                total_q3 += eval_folded_fm_q3_from_regs(
                    weights_->fm_table8[0], st_id, v, disc_p, pmask, pot_idx, stab_idx,
                    weights_->fm_v2_ptr8());
            } else if (use_fm16) {
                total_q3 += eval_folded_fm_q3_from_regs(
                    weights_->fm_table[0], st_id, v, disc_p, pmask, pot_idx, stab_idx,
                    weights_->fm_v2_ptr16());
            }
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        } else {
            (void)disc_o; (void)P; (void)O; (void)pmask; (void)pre_my_moves;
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

    inline int16_t eval_score_from_regs(int ply, const uint16x8_t v[kNumNeonRegs],
                                        uint8_t disc_p, uint8_t disc_o,
                                        uint64_t P, uint64_t O,
                                        uint8_t pmask,
                                        uint64_t pre_my_moves = ~0ULL) const noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            if (ds32_pure_ptr_ != nullptr) {
                const int st_id = stage_idx(ply);
                const auto& tab = active_stage(st_id);
                const StageMetaV3& meta = stage_meta_v3_[static_cast<size_t>(st_id)];
                int32_t total_q3 = v3_linear_q3_from_regs(tab, v, disc_p, &meta);
                uint8_t pot_idx = 32u, stab_idx = 16u;
                compute_pot_and_estab_idx_neon(P, O, pot_idx, stab_idx);
                total_q3 += static_cast<int32_t>(meta.parity_lut[pmask])
                          + static_cast<int32_t>(meta.potmob_diff[pot_idx])
                          + static_cast<int32_t>(meta.edge_stab_diff[stab_idx]);
                if (((ds32_stage_mask_ >> st_id) & 1ULL) != 0ULL) {
                    total_q3 += eval_ds32_pure_q3_from_regs<true>(
                        *ds32_pure_ptr_, st_id,
                        vreinterpretq_u64_u16(v[0]), vreinterpretq_u64_u16(v[1]),
                        vreinterpretq_u64_u16(v[4]), vreinterpretq_u64_u16(v[5]),
                        disc_p, pmask, pot_idx, stab_idx);
                }
                return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
            }
        }
        return eval_score_from_regs_slow(ply, v, disc_p, disc_o, P, O, pmask, pre_my_moves);
    }

    __attribute__((noinline))
    int16_t eval_score_from_regs_lazy_slow(int ply, const uint16x8_t v[kNumNeonRegs],
                                           uint8_t disc_p, uint8_t disc_o,
                                           uint64_t P, uint64_t O,
                                           uint8_t pmask,
                                           int alpha, int beta, int fg_margin,
                                           bool& out_lazy_hit,
                                           uint64_t pre_my_moves) const noexcept {
        if constexpr (PatternVer >= 3) {
            const bool use_ds   = use_nl_head_ && weights_->has_dual_screlu();
            const bool use_fm8  = use_nl_head_ && !use_ds && weights_->has_folded_fm8();
            const bool use_fm16 = use_nl_head_ && !use_ds && !use_fm8 && weights_->has_folded_fm16();
            if (use_ds || use_fm8 || use_fm16) {
                const int st_id = stage_idx(ply);
                const auto& tab = [&]() -> const auto& {
                    if constexpr (CanonD4) return weights_->canon_stages[static_cast<size_t>(st_id)];
                    else return weights_->stages[static_cast<size_t>(st_id)];
                }();
                int32_t total_q3 = v3_linear_q3_from_regs(tab, v, disc_p);
                const int32_t safe_margin = std::max(0, fg_margin);
                const int32_t pat_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                const int32_t glob_pad = stage_max_glob_units_[static_cast<size_t>(st_id)];
                if (pat_sc >= beta + safe_margin + glob_pad || pat_sc <= alpha - safe_margin - glob_pad) {
                    out_lazy_hit = true;
                    return static_cast<int16_t>(pat_sc);
                }
                uint8_t pot_idx = 32u, stab_idx = 16u;
                compute_pot_and_estab_idx_neon(P, O, pot_idx, stab_idx);
                total_q3 += static_cast<int32_t>(tab.parity_lut[pmask])
                          + static_cast<int32_t>(tab.potmob_diff[pot_idx])
                          + static_cast<int32_t>(tab.edge_stab_diff[stab_idx]);
                const int32_t lin_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                if (lin_sc >= beta + safe_margin || lin_sc <= alpha - safe_margin) {
                    out_lazy_hit = true;
                    return static_cast<int16_t>(lin_sc);
                }
                out_lazy_hit = false;
                if (use_ds) {
                    auto run_ds = [&](const auto& ds) noexcept -> int32_t {
                        uint8_t my_mob = 0u, opp_mob = 0u;
                        if (ds.use_exact_mob != 0u) {
                            const uint64_t my_mv = (pre_my_moves != ~0ULL) ? pre_my_moves : bb::get_moves(P, O);
                            my_mob  = mob_idx(my_mv);
                            opp_mob = mob_idx(bb::get_moves(O, P));
                        }
                        return eval_dual_screlu_q3_from_regs(
                            ds, st_id, v, disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob,
                            weights_->ds_pat_ext_ptr(), weights_->ds_l2_ptr());
                    };
                    total_q3 += weights_->has_dual_screlu32()
                        ? run_ds(weights_->ds_table32[0])
                        : run_ds(weights_->ds_table[0]);
                } else if (use_fm8) {
                    total_q3 += eval_folded_fm_q3_from_regs(
                        weights_->fm_table8[0], st_id, v, disc_p, pmask, pot_idx, stab_idx,
                        weights_->fm_v2_ptr8());
                } else {
                    total_q3 += eval_folded_fm_q3_from_regs(
                        weights_->fm_table[0], st_id, v, disc_p, pmask, pot_idx, stab_idx,
                        weights_->fm_v2_ptr16());
                }
                return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
            }
        }
        (void)alpha; (void)beta; (void)fg_margin;
        out_lazy_hit = false;
        return eval_score_from_regs(ply, v, disc_p, disc_o, P, O, pmask, pre_my_moves);
    }

    // Phase E34-A: Lazy-NL FastGate (NEON) — skips 531 KiB NL head on out-of-window NWS leaves
    inline int16_t eval_score_from_regs_lazy(int ply, const uint16x8_t v[kNumNeonRegs],
                                             uint8_t disc_p, uint8_t disc_o,
                                             uint64_t P, uint64_t O,
                                             uint8_t pmask,
                                             int alpha, int beta, int fg_margin,
                                             bool& out_lazy_hit,
                                             uint64_t pre_my_moves = ~0ULL) const noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            if (ds32_pure_ptr_ != nullptr) {
                const int st_id = stage_idx(ply);
                const auto& tab = active_stage(st_id);
                const StageMetaV3& meta = stage_meta_v3_[static_cast<size_t>(st_id)];
                int32_t total_q3 = v3_linear_q3_from_regs(tab, v, disc_p, &meta);
                const int32_t safe_margin = std::max(0, fg_margin);
                const int32_t pat_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                const int32_t glob_pad = meta.glob_pad;
                if (pat_sc >= beta + safe_margin + glob_pad || pat_sc <= alpha - safe_margin - glob_pad) {
                    out_lazy_hit = true;
                    return static_cast<int16_t>(pat_sc);
                }
                uint8_t pot_idx = 32u, stab_idx = 16u;
                compute_pot_and_estab_idx_neon(P, O, pot_idx, stab_idx);
                total_q3 += static_cast<int32_t>(meta.parity_lut[pmask])
                          + static_cast<int32_t>(meta.potmob_diff[pot_idx])
                          + static_cast<int32_t>(meta.edge_stab_diff[stab_idx]);
                const int32_t lin_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                if (lin_sc >= beta + safe_margin || lin_sc <= alpha - safe_margin) {
                    out_lazy_hit = true;
                    return static_cast<int16_t>(lin_sc);
                }
                out_lazy_hit = false;
                if (((ds32_stage_mask_ >> st_id) & 1ULL) != 0ULL) {
                    total_q3 += eval_ds32_pure_q3_from_regs<true>(
                        *ds32_pure_ptr_, st_id,
                        vreinterpretq_u64_u16(v[0]), vreinterpretq_u64_u16(v[1]),
                        vreinterpretq_u64_u16(v[4]), vreinterpretq_u64_u16(v[5]),
                        disc_p, pmask, pot_idx, stab_idx);
                }
                return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
            }
        }
        return eval_score_from_regs_lazy_slow(ply, v, disc_p, disc_o, P, O, pmask, alpha, beta, fg_margin, out_lazy_hit, pre_my_moves);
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

    template <typename TabT>
    static inline int32_t v3_linear_q3_from_eff(const TabT& tab,
                                                const uint16_t eff[kNumPatterns],
                                                uint8_t disc_p) noexcept {
        const int8_t*  w8  = tab.w_i8;
        const int16_t* w16 = tab.w_i16;
        int32_t sum_i8_a = 0;
        int32_t sum_i8_b = 0;
        int32_t sum_i8_c = 0;
        int32_t sum_i16  = 0;
        if constexpr (PatternVer == 4) {
            for (int p = 0;  p < 4;  ++p) sum_i8_a += w8[kV3I8Off[0]  + eff[p]];
            for (int p = 4;  p < 8;  ++p) sum_i8_a += w8[kV3I8Off[1]  + eff[p]];
            for (int p = 8;  p < 16; ++p) sum_i8_a += w8[kV3I8Off[2]  + eff[p]];
            for (int p = 16; p < 20; ++p) sum_i8_b += w8[kV3I8Off[3]  + eff[p]];
            for (int p = 20; p < 24; ++p) sum_i8_c += w8[kV3I8Off[4]  + eff[p]];
            for (int p = 24; p < 28; ++p) sum_i16  += w16[kV3I16Off[5] + eff[p]];
            for (int p = 28; p < 32; ++p) sum_i16  += w16[kV3I16Off[6] + eff[p]];
            for (int p = 32; p < 34; ++p) sum_i16  += w16[kV3I16Off[7] + eff[p]];
            for (int p = 34; p < 36; ++p) sum_i16  += w16[kV3I16Off[8] + eff[p]];
            for (int p = 36; p < 40; ++p) sum_i16  += w16[kV3I16Off[9] + eff[p]];
        } else {
            if constexpr (CanonD4) {
                for (int p = 0;  p < 4;  ++p) sum_i8_a += w8[kV3CanonI8Off[0]  + canon_lr5(eff[p])];
                for (int p = 4;  p < 8;  ++p) sum_i8_a += w8[kV3CanonI8Off[1]  + canon_lr5(eff[p])];
                for (int p = 8;  p < 12; ++p) sum_i8_b += w8[kV3CanonI8Off[2]  + canon_f4lr3(eff[p])];
                for (int p = 12; p < 16; ++p) sum_i8_a += w8[kV3CanonI8Off[3]  + canon_f4lr3(eff[p])];
                for (int p = 16; p < 24; ++p) sum_i8_a += w8[kV3CanonI8Off[4]  + eff[p]];
                for (int p = 24; p < 28; ++p) sum_i8_b += w8[kV3CanonI8Off[5]  + canon_f2lr4(eff[p])];
                for (int p = 28; p < 32; ++p) sum_i8_c += w8[kV3CanonI8Off[6]  + canon_f4lr3(eff[p])];
                for (int p = 32; p < 36; ++p) sum_i8_c += w8[kV3CanonI8Off[7]  + canon_lr5(eff[p])];
                for (int p = 36; p < 40; ++p) sum_i8_c += w8[kV3CanonI8Off[8]  + canon_lr5(eff[p])];
                for (int p = 40; p < 44; ++p) sum_i8_c += w8[kV3CanonI8Off[9]  + canon_lr5(eff[p])];
                for (int p = 44; p < 46; ++p) sum_i8_c += w8[kV3CanonI8Off[10] + canon_lr5(eff[p])];
                for (int p = 46; p < 48; ++p) sum_i16  += w16[kV3I16Off[11] + eff[p]];
                for (int p = 48; p < 52; ++p) sum_i16  += w16[kV3I16Off[12] + eff[p]];
                for (int p = 52; p < 56; ++p) sum_i16  += w16[kV3I16Off[13] + eff[p]];
                for (int p = 56; p < 60; ++p) sum_i8_a += w8[kV3CanonI8Off[14] + canon_lr5(eff[p])];
                for (int p = 60; p < 64; ++p) sum_i8_c += w8[kV3CanonI8Off[15] + canon_lr5(eff[p])];
            } else {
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
            }
        }
        return tab.linear_bias + sum_i16
             + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_a) << tab.stage_shift_a)
             + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_b) << tab.stage_shift_b)
             + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_c) << tab.stage_shift_c)
             + static_cast<int32_t>(tab.surplus[disc_p]);
    }

    inline int16_t eval_linear_from_eff(int ply, const uint16_t eff[kNumPatterns], uint8_t disc_p) const noexcept {
        const auto& tab = [&]() -> const auto& {
            if constexpr (CanonD4) return weights_->canon_stages[static_cast<size_t>(stage_idx(ply))];
            else return weights_->stages[static_cast<size_t>(stage_idx(ply))];
        }();
        if constexpr (PatternVer >= 3) {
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
                                       uint8_t pmask,
                                       uint64_t pre_my_moves = ~0ULL) const noexcept {
        const auto& tab = [&]() -> const auto& {
            if constexpr (CanonD4) return weights_->canon_stages[static_cast<size_t>(stage_idx(ply))];
            else return weights_->stages[static_cast<size_t>(stage_idx(ply))];
        }();
        if constexpr (PatternVer >= 3) {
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
                if (weights_->has_dual_screlu()) {
                    auto run_ds = [&](const auto& ds) noexcept -> int32_t {
                        uint8_t my_mob = 0u, opp_mob = 0u;
                        if (ds.use_exact_mob != 0u) {
                            const uint64_t my_mv = (pre_my_moves != ~0ULL) ? pre_my_moves : bb::get_moves(P, O);
                            my_mob  = mob_idx(my_mv);
                            opp_mob = mob_idx(bb::get_moves(O, P));
                        }
                        return eval_dual_screlu_q3_from_eff(
                            ds, stage_idx(ply), eff, disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob,
                            weights_->ds_pat_ext_ptr(), weights_->ds_l2_ptr());
                    };
                    total_q3 += weights_->has_dual_screlu32()
                        ? run_ds(weights_->ds_table32[0])
                        : run_ds(weights_->ds_table[0]);
                } else if (weights_->has_folded_fm8()) {
                    total_q3 += eval_folded_fm_q3_from_eff(
                        weights_->fm_table8[0], stage_idx(ply), eff, disc_p, pmask, pot_idx, stab_idx,
                        weights_->fm_v2_ptr8());
                } else if (weights_->has_folded_fm16()) {
                    total_q3 += eval_folded_fm_q3_from_eff(
                        weights_->fm_table[0], stage_idx(ply), eff, disc_p, pmask, pot_idx, stab_idx,
                        weights_->fm_v2_ptr16());
                } else if constexpr (kHasQuadBilinear) {
                    if (tab.qb_enabled) {
                        total_q3 += eval_quad_bilinear_q3(tab, eff, pmask, disc_p, disc_o);
                    }
                }
            }
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        } else {
            (void)disc_o; (void)P; (void)O; (void)pmask; (void)pre_my_moves;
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

    // Phase E34-A: Lazy-NL FastGate (Scalar) — bit-exact with eval_score_from_regs_lazy
    inline int16_t eval_score_from_eff_lazy(int ply, const uint16_t eff[kNumPatterns],
                                            uint8_t disc_p, uint8_t disc_o,
                                            uint64_t P, uint64_t O,
                                            uint8_t pmask,
                                            int alpha, int beta, int fg_margin,
                                            bool& out_lazy_hit,
                                            uint64_t pre_my_moves = ~0ULL) const noexcept {
        if constexpr (PatternVer >= 3) {
            const bool use_ds   = use_nl_head_ && weights_->has_dual_screlu();
            const bool use_fm8  = use_nl_head_ && !use_ds && weights_->has_folded_fm8();
            const bool use_fm16 = use_nl_head_ && !use_ds && !use_fm8 && weights_->has_folded_fm16();
            if (use_ds || use_fm8 || use_fm16) {
                const int st_id = stage_idx(ply);
                const auto& tab = [&]() -> const auto& {
                    if constexpr (CanonD4) return weights_->canon_stages[static_cast<size_t>(st_id)];
                    else return weights_->stages[static_cast<size_t>(st_id)];
                }();
                int32_t total_q3 = v3_linear_q3_from_eff(tab, eff, disc_p);
                const int32_t safe_margin = std::max(0, fg_margin);
                const int32_t pat_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                const int32_t glob_pad = stage_max_glob_units_[static_cast<size_t>(st_id)];
                if (pat_sc >= beta + safe_margin + glob_pad || pat_sc <= alpha - safe_margin - glob_pad) {
                    out_lazy_hit = true;
                    return static_cast<int16_t>(pat_sc);
                }
                uint8_t pot_idx = 32u, stab_idx = 16u;
#if defined(__ARM_NEON) || defined(__aarch64__)
                compute_pot_and_estab_idx_neon(P, O, pot_idx, stab_idx);
#else
                compute_pot_and_estab_idx_scalar(P, O, pot_idx, stab_idx);
#endif
                total_q3 += static_cast<int32_t>(tab.parity_lut[pmask])
                          + static_cast<int32_t>(tab.potmob_diff[pot_idx])
                          + static_cast<int32_t>(tab.edge_stab_diff[stab_idx]);
                const int32_t lin_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                if (lin_sc >= beta + safe_margin || lin_sc <= alpha - safe_margin) {
                    out_lazy_hit = true;
                    return static_cast<int16_t>(lin_sc);
                }
                out_lazy_hit = false;
                if (use_ds) {
                    auto run_ds = [&](const auto& ds) noexcept -> int32_t {
                        uint8_t my_mob = 0u, opp_mob = 0u;
                        if (ds.use_exact_mob != 0u) {
                            const uint64_t my_mv = (pre_my_moves != ~0ULL) ? pre_my_moves : bb::get_moves(P, O);
                            my_mob  = mob_idx(my_mv);
                            opp_mob = mob_idx(bb::get_moves(O, P));
                        }
                        return eval_dual_screlu_q3_from_eff(
                            ds, st_id, eff, disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob,
                            weights_->ds_pat_ext_ptr(), weights_->ds_l2_ptr());
                    };
                    total_q3 += weights_->has_dual_screlu32()
                        ? run_ds(weights_->ds_table32[0])
                        : run_ds(weights_->ds_table[0]);
                } else if (use_fm8) {
                    total_q3 += eval_folded_fm_q3_from_eff(
                        weights_->fm_table8[0], st_id, eff, disc_p, pmask, pot_idx, stab_idx,
                        weights_->fm_v2_ptr8());
                } else {
                    total_q3 += eval_folded_fm_q3_from_eff(
                        weights_->fm_table[0], st_id, eff, disc_p, pmask, pot_idx, stab_idx,
                        weights_->fm_v2_ptr16());
                }
                return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
            }
        }
        (void)alpha; (void)beta; (void)fg_margin;
        out_lazy_hit = false;
        return eval_score_from_eff(ply, eff, disc_p, disc_o, P, O, pmask, pre_my_moves);
    }

    inline EvalOutput eval_full_with_sigma(int ply, const uint16_t eff[kNumPatterns],
                                           uint8_t disc_p, uint8_t disc_o,
                                           uint64_t P, uint64_t O,
                                           uint8_t pmask,
                                           uint64_t pre_my_moves = ~0ULL) const noexcept {
        const int16_t sc = eval_score_from_eff(ply, eff, disc_p, disc_o, P, O, pmask, pre_my_moves);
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
        const uint8_t* vp = active_var_ptr(stage_idx(ply));
        uint32_t var_sum = 0u;
        if constexpr (PatternVer == 4) {
            const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
            const uint64_t q3_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[3]), 0);
            const uint64_t q3_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[3]), 1);
            const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
            const uint64_t q4_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 1);
            var_sum = sum4_same_type_u8(vp + 0u,     q0_lo)
                    + sum4_same_type_u8(vp + 59049u, q3_lo)
                    + sum4_same_type_u8(vp + 65610u, q3_hi)
                    + static_cast<uint32_t>(vp[72171u + static_cast<uint16_t>(q4_lo >> 32)])
                    + static_cast<uint32_t>(vp[72171u + static_cast<uint16_t>(q4_lo >> 48)])
                    + sum4_same_type_u8(vp + 78732u, q4_hi);
        } else {
            const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
            const uint64_t q0_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 1);
            const uint64_t q3_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[3]), 1);
            const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
            const uint64_t q4_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 1);
            const uint64_t q5_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[5]), 0);
            const uint64_t q5_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[5]), 1);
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
        }
        if (var_sum == 0u) return 0u;
        const uint32_t lut_i = std::clamp<uint32_t>((var_sum + 4u) >> 3, 1u, 255u);
        return p2core_sqrt_lut()[lut_i];
    }

    inline EvalOutput eval_full_with_sigma_from_regs(int ply, const uint16x8_t v[kNumNeonRegs],
                                                     uint8_t disc_p, uint8_t disc_o,
                                                     uint64_t P, uint64_t O,
                                                     uint8_t pmask,
                                                     uint64_t pre_my_moves = ~0ULL) const noexcept {
        const int16_t sc  = eval_score_from_regs(ply, v, disc_p, disc_o, P, O, pmask, pre_my_moves);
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

        // Pattern types ordered strictly by spatial group (v1..v3: 8x8=64, v4: 5x8=40):
        const std::array<BaseDef, kNumTypes> bases = [&]() constexpr -> std::array<BaseDef, kNumTypes> {
            if constexpr (PatternVer == 4) {
                return std::array<BaseDef, kNumTypes>{{
                    // G0 (8): Edge+2X (4, var) + Corner3x3+Diag (4)
                    {10, 0, 1, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,1),c(1,6)}},
                    {10, 0, 0, {c(0,0),c(0,1),c(0,2),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(2,2),c(3,3)}},
                    // G1 (8): Corner2x5 (8)
                    {10, 1, 0, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(1,0),c(1,1),c(1,2),c(1,3),c(1,4)}},
                    // G2 (8): Corner10_tri (4) + Line2+2C (4)
                    {10, 2, 0, {c(0,0),c(0,1),c(0,2),c(0,3),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(3,0)}},
                    {10, 2, 0, {c(1,0),c(1,1),c(1,2),c(1,3),c(1,4),c(1,5),c(1,6),c(1,7),c(0,1),c(0,6)}},
                    // G3 (8): Line3 (4, var, i16) + Line4 (4, var, i16)
                    { 8, 3, 1, {c(2,0),c(2,1),c(2,2),c(2,3),c(2,4),c(2,5),c(2,6),c(2,7),0,0}},
                    { 8, 3, 1, {c(3,0),c(3,1),c(3,2),c(3,3),c(3,4),c(3,5),c(3,6),c(3,7),0,0}},
                    // G4 (8): Diag8 (2, i16) + Center2x4 (2, var, i16) + Diag7+2Cnr (4, var, i16)
                    { 8, 4, 0, {c(0,0),c(1,1),c(2,2),c(3,3),c(4,4),c(5,5),c(6,6),c(7,7),0,0}},
                    { 8, 4, 1, {c(2,3),c(2,4),c(3,3),c(3,4),c(4,3),c(4,4),c(5,3),c(5,4),0,0}},
                    { 9, 4, 1, {c(0,1),c(1,2),c(2,3),c(3,4),c(4,5),c(5,6),c(6,7),c(0,0),c(7,7),0}}
                }};
            } else if constexpr (PatternVer == 3) {
                return std::array<BaseDef, kNumTypes>{{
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
                }};
            } else {
                return std::array<BaseDef, kNumTypes>{{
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
            }
        }();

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
                    uint16_t cell_w[10]{};
                    uint32_t pat_max_idx   = sc - 1u;
                    uint32_t pat_empty_idx = (sc - 1u) / 2u;
                    for (int i = 0; i < k; ++i) cell_w[i] = static_cast<uint16_t>(pow3_arr[i]);
                    if constexpr (CanonD4) {
                        auto assign_lr5 = [&](const int Lp[5], const int Rp[5]) {
                            static constexpr uint16_t kLw[5] = {1u, 3u, 9u, 27u, 81u};
                            static constexpr uint16_t kRw[5] = {256u, 768u, 2304u, 6912u, 20736u};
                            for (int j = 0; j < 5; ++j) {
                                cell_w[Lp[j]] = kLw[j];
                                cell_w[Rp[j]] = kRw[j];
                            }
                            pat_max_idx   = 0xF2F2u;
                            pat_empty_idx = 0x7979u;
                        };
                        auto assign_f4lr3 = [&](const int Fp[4], const int Lp[3], const int Rp[3]) {
                            static constexpr uint16_t kFw[4] = {1u, 3u, 9u, 27u};
                            static constexpr uint16_t kLw[3] = {81u, 243u, 729u};
                            static constexpr uint16_t kRw[3] = {2187u, 6561u, 19683u};
                            for (int j = 0; j < 4; ++j) cell_w[Fp[j]] = kFw[j];
                            for (int j = 0; j < 3; ++j) {
                                cell_w[Lp[j]] = kLw[j];
                                cell_w[Rp[j]] = kRw[j];
                            }
                            pat_max_idx   = 59048u;
                            pat_empty_idx = 29524u;
                        };
                        if (tid == 0 || tid == 1 || tid == 7 || tid == 8 || tid == 9 || tid == 10 || tid == 14) {
                            static constexpr int kLp[5] = {0, 1, 2, 3, 8};
                            static constexpr int kRp[5] = {7, 6, 5, 4, 9};
                            assign_lr5(kLp, kRp);
                        } else if (tid == 15) {
                            static constexpr int kLp[5] = {0, 1, 4, 5, 6};
                            static constexpr int kRp[5] = {3, 2, 9, 8, 7};
                            assign_lr5(kLp, kRp);
                        } else if (tid == 2) {
                            static constexpr int kFp[4] = {0, 1, 2, 3};
                            static constexpr int kLp[3] = {4, 6, 8};
                            static constexpr int kRp[3] = {5, 7, 9};
                            assign_f4lr3(kFp, kLp, kRp);
                        } else if (tid == 3) {
                            static constexpr int kFp[4] = {0, 4, 8, 9};
                            static constexpr int kLp[3] = {1, 2, 5};
                            static constexpr int kRp[3] = {3, 6, 7};
                            assign_f4lr3(kFp, kLp, kRp);
                        } else if (tid == 6) {
                            static constexpr int kFp[4] = {0, 1, 5, 9};
                            static constexpr int kLp[3] = {2, 3, 6};
                            static constexpr int kRp[3] = {4, 7, 8};
                            assign_f4lr3(kFp, kLp, kRp);
                        } else if (tid == 5) {
                            static constexpr int kFp[2] = {0, 5};
                            static constexpr int kLp[4] = {1, 2, 3, 6};
                            static constexpr int kRp[4] = {4, 7, 9, 8};
                            static constexpr uint16_t kFw[2] = {1u, 3u};
                            static constexpr uint16_t kLw[4] = {9u, 27u, 81u, 243u};
                            static constexpr uint16_t kRw[4] = {729u, 2187u, 6561u, 19683u};
                            for (int j = 0; j < 2; ++j) cell_w[kFp[j]] = kFw[j];
                            for (int j = 0; j < 4; ++j) {
                                cell_w[kLp[j]] = kLw[j];
                                cell_w[kRp[j]] = kRw[j];
                            }
                            pat_max_idx   = 59048u;
                            pat_empty_idx = 29524u;
                        }
                    }
                    ps.max_idx     = pat_max_idx;
                    ps.empty_idx   = pat_empty_idx;
                    ps.w_offset    = w_cur;
                    ps.var_offset  = bd.has_var ? v_cur : 0u;
                    tbl.max_idx_arr[static_cast<size_t>(pat_idx)] = static_cast<uint16_t>(pat_max_idx);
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
                            cell_w[i],
                            static_cast<uint8_t>(pat_idx)
                        };
                        tbl.delta_pow3[sq][static_cast<size_t>(pat_idx)] = cell_w[i];
                        tbl.delta_pow3_x2[sq][static_cast<size_t>(pat_idx)] = static_cast<uint16_t>(cell_w[i] << 1);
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

    inline static const PatternTables kTables = build_tables();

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
    static_assert(sizeof(EvalFrame) == ((PatternVer == 4) ? 128 : 192),
                  "EvalFrame must be 128 bytes (v4) or 192 bytes (v1..v3)");

    std::shared_ptr<const Weights> weights_;
    std::shared_ptr<const RuntimeV3Data> rt_v3_;
    const PatternTables* active_tbl_ptr_ = &kTables;
    const StageTable* active_stages_ptr_ = nullptr;
    const VarStageTable* active_var_stages_ptr_ = nullptr;
    const DualScreluTable32* ds32_pure_ptr_ = nullptr;
    uint64_t ds32_stage_mask_ = 0ULL;
    int  num_stages_  = kDefaultStages;
    bool use_nl_head_ = true;
    bool use_sigma_   = true;
    EvalFrame stack_[kMaxStackDepth]{};
    int sp_ = 0;
    int overflow_depth_ = 0;
    std::array<int32_t, kMaxStages> stage_max_glob_units_{};
    std::array<StageMetaV3, kMaxStages> stage_meta_v3_{};
};

using P2CoreEval   = P2CoreEvalBase<1>;
using P2CoreV2Eval = P2CoreEvalBase<2>;
using P2CoreV3Eval      = P2CoreEvalBase<3>;
using P2CoreV3CanonEval = P2CoreEvalBase<3, true>;
using P2CoreV4Eval      = P2CoreEvalBase<4>;

} // namespace p2c::eval
