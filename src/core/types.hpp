#pragma once

#include <array>
#include <cstdint>

namespace p2c {

// Single unified score space constants
// Endgame solver internal range: [-64, +64] (pure disc difference)
// Midgame search / TT / training sample range: [-8192, +8192] (1 disc = 128)
constexpr int SCORE_UNIT  = 128;
constexpr int SCORE_MAX   = 8192;   // 64 * 128
constexpr int SCORE_INF   = 16000;
constexpr int SCORE_ABORT = 30000;

constexpr uint8_t MOVE_NONE = 64;
constexpr uint8_t MOVE_PASS = 65;

// TrainingSample::flags bit definitions
constexpr uint8_t FLAG_ENDGAME_EXACT     = 1u << 0;
constexpr uint8_t FLAG_OFFPOLICY_TRUNCATE = 1u << 1;
constexpr uint8_t FLAG_GAME_END          = 1u << 2;
constexpr uint8_t FLAG_AFTER_PASS        = 1u << 3;
constexpr uint8_t FLAG_TREESTRAP_NODE    = 1u << 4;
constexpr uint8_t FLAG_BOUND_LOWER       = 1u << 5;
constexpr uint8_t FLAG_BOUND_UPPER       = 1u << 6;

// C++17 safe floor/ceil division by 128 avoiding negative right-shift UB/impl-def.
inline constexpr int floor_div128(int x) noexcept {
    return (x >= 0) ? (x / 128) : -((-x + 127) / 128);
}

inline constexpr int ceil_div128(int x) noexcept {
    return (x >= 0) ? ((x + 127) / 128) : -((-x) / 128);
}

// 4-quadrant masks (sq = row * 8 + col, bit 0 = a1, bit 63 = h8)
// Q0: rows 0..3, cols 0..3; Q1: rows 0..3, cols 4..7
// Q2: rows 4..7, cols 0..3; Q3: rows 4..7, cols 4..7
constexpr std::array<uint64_t, 4> QUADRANT_MASK = {
    0x0F0F0F0FULL,
    0xF0F0F0F0ULL,
    0x0F0F0F0F00000000ULL,
    0xF0F0F0F000000000ULL
};

constexpr std::array<uint8_t, 64> make_quadrant_bits() noexcept {
    std::array<uint8_t, 64> arr{};
    for (int sq = 0; sq < 64; ++sq) {
        int q = ((sq >> 2) & 1) | ((sq >> 4) & 2);
        arr[sq] = static_cast<uint8_t>(1u << q);
    }
    return arr;
}

constexpr std::array<uint8_t, 64> QUADRANT_BIT = make_quadrant_bits();

constexpr std::array<uint64_t, 16> make_parity_masks() noexcept {
    std::array<uint64_t, 16> arr{};
    for (int p = 0; p < 16; ++p) {
        uint64_t m = 0ULL;
        if (p & 1) m |= QUADRANT_MASK[0];
        if (p & 2) m |= QUADRANT_MASK[1];
        if (p & 4) m |= QUADRANT_MASK[2];
        if (p & 8) m |= QUADRANT_MASK[3];
        arr[p] = m;
    }
    return arr;
}

constexpr std::array<uint64_t, 16> PARITY_MASK = make_parity_masks();

constexpr std::array<uint64_t, 64> make_neighbor_masks() noexcept {
    std::array<uint64_t, 64> arr{};
    for (int sq = 0; sq < 64; ++sq) {
        int r0 = sq >> 3;
        int c0 = sq & 7;
        uint64_t mask = 0ULL;
        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                if (dr == 0 && dc == 0) continue;
                int r = r0 + dr;
                int c = c0 + dc;
                if (r >= 0 && r < 8 && c >= 0 && c < 8) {
                    mask |= (1ULL << (r * 8 + c));
                }
            }
        }
        arr[sq] = mask;
    }
    return arr;
}

constexpr std::array<uint64_t, 64> NEIGHBOR_MASK = make_neighbor_masks();

} // namespace p2c
