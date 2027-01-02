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
#include "eval/p2core/types.hpp"
#include "eval/p2core/weights_io.hpp"
#include "eval/p2core/eval_d1_batch.hpp"
#include "eval/p2core/eval_linear_neon.hpp"
#include "eval/p2core/eval_ds32_l2_neon.hpp"
#include "eval/p2core/eval_ds32_neon.hpp"
#include "eval/p2core/eval_p10_neon.hpp"
#include "eval/p2core/eval_scalar_ref.hpp"
};

using P2CoreEval   = P2CoreEvalBase<1>;
using P2CoreV2Eval = P2CoreEvalBase<2>;
using P2CoreV3Eval      = P2CoreEvalBase<3>;
using P2CoreV3CanonEval = P2CoreEvalBase<3, true>;
using P2CoreV4Eval      = P2CoreEvalBase<4>;

} // namespace p2c::eval
