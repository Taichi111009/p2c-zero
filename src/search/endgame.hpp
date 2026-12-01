#pragma once

#include <algorithm>
#include <cstdint>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/hash.hpp"
#include "core/types.hpp"
#include "search/tt.hpp"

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

// Root wrapper returning exact disc diff [-64, +64] and optimal move (TT OFF).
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

// -----------------------------------------------------------------------------
// M1-b: TT-enabled endgame alpha-beta + NWS root driver
// -----------------------------------------------------------------------------
namespace detail {

inline int solve_endgame_no_tt(uint64_t P, uint64_t O, int alpha, int beta,
                               uint8_t parity, uint64_t& nodes) noexcept {
    ++nodes;
    if ((P | O) == ~0ULL) {
        return final_disc_diff(P, O);
    }
    uint64_t moves = bb::get_moves(P, O);
    if (moves == 0ULL) {
        if (bb::get_moves(O, P) == 0ULL) {
            return final_disc_diff(P, O);
        }
        return -solve_endgame_no_tt(O, P, -beta, -alpha, parity, nodes);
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
            int sc = -solve_endgame_no_tt(
                O ^ fl, P ^ fl ^ (1ULL << sq),
                -beta, -alpha,
                static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]),
                nodes
            );
            if (sc > best) {
                best = sc;
                if (best > alpha) {
                    alpha = best;
                    if (alpha >= beta) return best;
                }
            }
            m &= (m - 1);
        }
    }
    return best;
}

} // namespace detail

inline int solve_endgame_tt(uint64_t P, uint64_t O, int alpha, int beta,
                            uint8_t parity, int empties,
                            TranspositionTable& tt, uint8_t gen,
                            uint64_t& nodes) noexcept {
    if (empties < 10) {
        return detail::solve_endgame_no_tt(P, O, alpha, beta, parity, nodes);
    }

    ++nodes;
    uint64_t moves = bb::get_moves(P, O);
    if (moves == 0ULL) {
        if (bb::get_moves(O, P) == 0ULL) {
            return final_disc_diff(P, O);
        }
        return -solve_endgame_tt(O, P, -beta, -alpha, parity, empties, tt, gen, nodes);
    }

    const uint64_t key = hash_board(P, O);
    TTData td{};
    uint8_t tt_m1 = MOVE_NONE;
    uint8_t tt_m2 = MOVE_NONE;

    if (tt.probe(key, td)) {
        tt_m1 = td.best_move;
        tt_m2 = td.second_move;
        if (td.is_exact && td.mpc_level == 0 && td.depth >= empties) {
            if (td.score_lo >= beta) return td.score_lo;
            if (td.score_hi <= alpha) return td.score_hi;
            if (td.score_lo == td.score_hi) return td.score_lo;
            if (td.score_lo > alpha) alpha = td.score_lo;
            if (td.score_hi < beta) beta = td.score_hi;
            if (alpha >= beta) return td.score_lo;
        }
    }

    const int a0 = alpha;
    const int b0 = beta;
    int best = -65;
    uint8_t best_sq = MOVE_NONE;

    auto try_move = [&](int sq) -> bool {
        uint64_t fl = bb::calc_flip(P, O, sq);
        uint64_t cP = O ^ fl;
        uint64_t cO = P ^ fl ^ (1ULL << sq);
        if (empties - 1 >= 10) {
            tt.prefetch(hash_board(cP, cO));
        }
        int sc = -solve_endgame_tt(
            cP, cO, -beta, -alpha,
            static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]),
            empties - 1, tt, gen, nodes
        );
        if (sc > best) {
            best = sc;
            best_sq = static_cast<uint8_t>(sq);
            if (best > alpha) {
                alpha = best;
                if (alpha >= beta) {
                    return true; // beta cutoff
                }
            }
        }
        return false;
    };

    bool cutoff = false;
    if (tt_m1 < 64 && ((moves >> tt_m1) & 1ULL)) {
        moves &= ~(1ULL << tt_m1);
        cutoff = try_move(tt_m1);
    }
    if (!cutoff && tt_m2 < 64 && ((moves >> tt_m2) & 1ULL)) {
        moves &= ~(1ULL << tt_m2);
        cutoff = try_move(tt_m2);
    }

    if (!cutoff && moves != 0ULL) {
        uint64_t odd_mask = 0ULL;
        if (parity & 1u) odd_mask |= QUADRANT_MASK[0];
        if (parity & 2u) odd_mask |= QUADRANT_MASK[1];
        if (parity & 4u) odd_mask |= QUADRANT_MASK[2];
        if (parity & 8u) odd_mask |= QUADRANT_MASK[3];

        uint64_t phases[2] = {moves & odd_mask, moves & ~odd_mask};
        for (int phase = 0; phase < 2 && !cutoff; ++phase) {
            uint64_t m = phases[phase];
            while (m) {
                int sq = bb::ctz(m);
                m &= (m - 1);
                if (try_move(sq)) {
                    cutoff = true;
                    break;
                }
            }
        }
    }

    // is_exact == 1 stores raw disc diff [-64, +64] directly.
    int16_t store_lo = (best > a0) ? static_cast<int16_t>(best) : static_cast<int16_t>(-SCORE_INF);
    int16_t store_hi = (best < b0) ? static_cast<int16_t>(best) : static_cast<int16_t>(SCORE_INF);
    tt.store(key, static_cast<uint8_t>(empties), true, 0, store_lo, store_hi, best_sq, gen);
    return best;
}

namespace detail {

inline int solve_endgame_root_window(uint64_t P, uint64_t O, int alpha, int beta,
                                     uint8_t parity, int empties,
                                     TranspositionTable& tt, uint8_t gen,
                                     int& out_best_move, uint64_t& nodes) noexcept {
    ++nodes;
    uint64_t moves = bb::get_moves(P, O);
    const uint64_t key = hash_board(P, O);
    TTData td{};
    uint8_t tt_m1 = MOVE_NONE;
    uint8_t tt_m2 = MOVE_NONE;
    if (empties >= 10 && tt.probe(key, td)) {
        tt_m1 = td.best_move;
        tt_m2 = td.second_move;
    }

    const int a0 = alpha;
    const int b0 = beta;
    int best = -65;
    uint8_t best_sq = MOVE_NONE;

    auto try_move = [&](int sq) -> bool {
        uint64_t fl = bb::calc_flip(P, O, sq);
        uint64_t cP = O ^ fl;
        uint64_t cO = P ^ fl ^ (1ULL << sq);
        if (empties - 1 >= 10) {
            tt.prefetch(hash_board(cP, cO));
        }
        int sc = -solve_endgame_tt(
            cP, cO, -beta, -alpha,
            static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]),
            empties - 1, tt, gen, nodes
        );
        if (sc > best) {
            best = sc;
            best_sq = static_cast<uint8_t>(sq);
            if (best > alpha) {
                alpha = best;
                if (alpha >= beta) {
                    return true;
                }
            }
        }
        return false;
    };

    bool cutoff = false;
    if (tt_m1 < 64 && ((moves >> tt_m1) & 1ULL)) {
        moves &= ~(1ULL << tt_m1);
        cutoff = try_move(tt_m1);
    }
    if (!cutoff && tt_m2 < 64 && ((moves >> tt_m2) & 1ULL)) {
        moves &= ~(1ULL << tt_m2);
        cutoff = try_move(tt_m2);
    }
    if (!cutoff && moves != 0ULL) {
        uint64_t odd_mask = 0ULL;
        if (parity & 1u) odd_mask |= QUADRANT_MASK[0];
        if (parity & 2u) odd_mask |= QUADRANT_MASK[1];
        if (parity & 4u) odd_mask |= QUADRANT_MASK[2];
        if (parity & 8u) odd_mask |= QUADRANT_MASK[3];

        uint64_t phases[2] = {moves & odd_mask, moves & ~odd_mask};
        for (int phase = 0; phase < 2 && !cutoff; ++phase) {
            uint64_t m = phases[phase];
            while (m) {
                int sq = bb::ctz(m);
                m &= (m - 1);
                if (try_move(sq)) {
                    cutoff = true;
                    break;
                }
            }
        }
    }

    out_best_move = static_cast<int>(best_sq);
    if (empties >= 10) {
        int16_t store_lo = (best > a0) ? static_cast<int16_t>(best) : static_cast<int16_t>(-SCORE_INF);
        int16_t store_hi = (best < b0) ? static_cast<int16_t>(best) : static_cast<int16_t>(SCORE_INF);
        tt.store(key, static_cast<uint8_t>(empties), true, 0, store_lo, store_hi, best_sq, gen);
    }
    return best;
}

} // namespace detail

// Root NWS (Null-Window Search) endgame driver returning exact disc diff [-64, +64].
inline int solve_endgame_nws(uint64_t P, uint64_t O, TranspositionTable& tt, uint8_t gen,
                             int& best_move, uint64_t& nodes, int initial_guess = 0) noexcept {
    int empties = 64 - bb::popcount(P | O);
    if (empties == 0) {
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
        int dummy_move = MOVE_NONE;
        return -solve_endgame_nws(O, P, tt, gen, dummy_move, nodes, -initial_guess);
    }

    const uint8_t parity = compute_parity(P, O);
    int lo = -64;
    int hi = 64;
    best_move = MOVE_NONE;

    // Snap initial_guess to even integer in (lo, hi]
    int test = (initial_guess + 1) & ~1;
    if (test <= lo) test = lo + 2;
    if (test > hi)  test = hi;

    while (lo < hi) {
        int step_move = MOVE_NONE;
        int sc = detail::solve_endgame_root_window(
            P, O, test - 1, test, parity, empties, tt, gen, step_move, nodes
        );

        if (sc >= test) {
            best_move = step_move;
            int even_sc = (sc & 1) ? (sc + 1) : sc;
            if (even_sc < test) even_sc = test;
            if (even_sc > hi) even_sc = hi;
            lo = even_sc;
        } else {
            int even_sc = (sc & 1) ? (sc - 1) : sc;
            if (even_sc > test - 2) even_sc = test - 2;
            if (even_sc < lo) even_sc = lo;
            hi = even_sc;
        }

        if (lo < hi) {
            int half = (hi - lo) / 2;
            test = lo + ((half + 1) & ~1);
            if (test <= lo) test = lo + 2;
        }
    }

    if (best_move == MOVE_NONE) {
        // True score == -64 (every legal move achieves -64)
        best_move = bb::ctz(moves);
    }
    return lo;
}

} // namespace p2c::search
