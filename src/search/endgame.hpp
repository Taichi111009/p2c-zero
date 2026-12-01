#pragma once

#include <cstdint>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/types.hpp"

namespace p2c::search {

// Pure unpruned negamax oracle for Layer 2 verification (0 optimizations).
inline int solve_minimax_naive(uint64_t P, uint64_t O) noexcept {
    if ((P | O) == ~0ULL) {
        return final_disc_diff(P, O);
    }
    uint64_t moves = bb::get_moves(P, O);
    if (moves == 0ULL) {
        if (bb::get_moves(O, P) == 0ULL) {
            return final_disc_diff(P, O);
        }
        return -solve_minimax_naive(O, P);
    }
    int best = -65;
    while (moves) {
        int sq = bb::ctz(moves);
        uint64_t fl = bb::calc_flip(P, O, sq);
        int sc = -solve_minimax_naive(O ^ fl, P ^ fl ^ (1ULL << sq));
        if (sc > best) best = sc;
        moves &= (moves - 1);
    }
    return best;
}

// M1-a minimal endgame alpha-beta solver with 4-quadrant parity ordering (no TT).
inline int solve_endgame_ab(uint64_t P, uint64_t O, int alpha, int beta, uint8_t parity) noexcept {
    if ((P | O) == ~0ULL) {
        return final_disc_diff(P, O);
    }
    uint64_t moves = bb::get_moves(P, O);
    if (moves == 0ULL) {
        if (bb::get_moves(O, P) == 0ULL) {
            return final_disc_diff(P, O);
        }
        return -solve_endgame_ab(O, P, -beta, -alpha, parity);
    }

    uint64_t odd_mask = 0ULL;
    if (parity & 1u) odd_mask |= QUADRANT_MASK[0];
    if (parity & 2u) odd_mask |= QUADRANT_MASK[1];
    if (parity & 4u) odd_mask |= QUADRANT_MASK[2];
    if (parity & 8u) odd_mask |= QUADRANT_MASK[3];

    uint64_t phases[2] = {moves & odd_mask, moves & ~odd_mask};
    int best = -65;

    for (int phase = 0; phase < 2; ++phase) {
        uint64_t m = phases[phase];
        while (m) {
            int sq = bb::ctz(m);
            uint64_t fl = bb::calc_flip(P, O, sq);
            int sc = -solve_endgame_ab(
                O ^ fl, P ^ fl ^ (1ULL << sq),
                -beta, -alpha,
                static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq])
            );
            if (sc > best) {
                best = sc;
                if (best > alpha) {
                    alpha = best;
                    if (alpha >= beta) {
                        return best;
                    }
                }
            }
            m &= (m - 1);
        }
    }
    return best;
}

// Root wrapper returning exact disc diff [-64, +64] and optimal move.
inline int solve_endgame_ab_root(uint64_t P, uint64_t O, int& best_move) noexcept {
    if ((P | O) == ~0ULL) {
        best_move = MOVE_NONE;
        return final_disc_diff(P, O);
    }
    uint64_t moves = bb::get_moves(P, O);
    if (moves == 0ULL) {
        if (bb::get_moves(O, P) == 0ULL) {
            best_move = MOVE_NONE;
            return final_disc_diff(P, O);
        }
        best_move = MOVE_PASS;
        uint8_t parity = compute_parity(P, O);
        return -solve_endgame_ab(O, P, -64, 64, parity);
    }

    uint8_t parity = compute_parity(P, O);
    uint64_t odd_mask = 0ULL;
    if (parity & 1u) odd_mask |= QUADRANT_MASK[0];
    if (parity & 2u) odd_mask |= QUADRANT_MASK[1];
    if (parity & 4u) odd_mask |= QUADRANT_MASK[2];
    if (parity & 8u) odd_mask |= QUADRANT_MASK[3];

    uint64_t phases[2] = {moves & odd_mask, moves & ~odd_mask};
    int alpha = -64;
    const int beta = 64;
    int best = -65;
    best_move = MOVE_NONE;

    for (int phase = 0; phase < 2; ++phase) {
        uint64_t m = phases[phase];
        while (m) {
            int sq = bb::ctz(m);
            uint64_t fl = bb::calc_flip(P, O, sq);
            int sc = -solve_endgame_ab(
                O ^ fl, P ^ fl ^ (1ULL << sq),
                -beta, -alpha,
                static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq])
            );
            if (sc > best) {
                best = sc;
                best_move = sq;
                if (best > alpha) {
                    alpha = best;
                }
            }
            m &= (m - 1);
        }
    }
    return best;
}

} // namespace p2c::search
