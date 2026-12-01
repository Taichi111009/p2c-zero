#pragma once

#include <cstdint>
#include <string>

#include "core/bitboard_simd.hpp"
#include "core/types.hpp"

namespace p2c {

struct Board {
    uint64_t P; // Current player discs
    uint64_t O; // Opponent discs

    static constexpr Board initial() noexcept {
        // e4 (28), d5 (35) for Black; d4 (27), e5 (36) for White
        return Board{0x0000000810000000ULL, 0x0000001008000000ULL};
    }

    int empties() const noexcept {
        return 64 - bb::popcount(P | O);
    }

    uint64_t legal_moves() const noexcept {
        return bb::get_moves(P, O);
    }
};

// Official WOF rule: empty squares are added to the winner's disc difference.
inline int final_disc_diff(uint64_t P, uint64_t O) noexcept {
    int p = bb::popcount(P);
    int o = bb::popcount(O);
    int diff = p - o;
    int empties = 64 - p - o;
    if (diff > 0) return diff + empties;
    if (diff < 0) return diff - empties;
    return 0;
}

inline Board apply_move(Board b, int sq, uint64_t flipped) noexcept {
    return Board{b.O ^ flipped, b.P ^ flipped ^ (1ULL << sq)};
}

inline Board apply_pass(Board b) noexcept {
    return Board{b.O, b.P};
}

// Compute 4-bit quadrant parity of empty squares (~(P | O))
inline uint8_t compute_parity(uint64_t P, uint64_t O) noexcept {
    uint64_t empty = ~(P | O);
    uint8_t parity = 0;
    for (int q = 0; q < 4; ++q) {
        if (bb::popcount(empty & QUADRANT_MASK[q]) & 1) {
            parity |= static_cast<uint8_t>(1u << q);
        }
    }
    return parity;
}

inline std::string move_to_string(int sq) {
    if (sq == MOVE_PASS) return "PS";
    if (sq < 0 || sq >= 64) return "--";
    char buf[3] = {
        static_cast<char>('a' + (sq & 7)),
        static_cast<char>('1' + (sq >> 3)),
        '\0'
    };
    return std::string(buf);
}

inline Board board_from_string(const std::string& s, char player_char = 'X') {
    // 64 chars: 'X' = black, 'O' = white, '.' / '-' = empty
    uint64_t x_bb = 0, o_bb = 0;
    int sq = 0;
    for (char ch : s) {
        if (ch == 'X' || ch == 'x' || ch == 'B' || ch == 'b') {
            if (sq < 64) x_bb |= (1ULL << sq++);
        } else if (ch == 'O' || ch == 'o' || ch == 'W' || ch == 'w') {
            if (sq < 64) o_bb |= (1ULL << sq++);
        } else if (ch == '.' || ch == '-') {
            if (sq < 64) ++sq;
        }
    }
    if (player_char == 'X' || player_char == 'x' || player_char == 'B' || player_char == 'b') {
        return Board{x_bb, o_bb};
    }
    return Board{o_bb, x_bb};
}

} // namespace p2c
