#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <thread>
#include <vector>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/hash.hpp"
#include "core/types.hpp"
#include "eval/endgame_mo.hpp"
#include "search/stability.hpp"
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

    const uint64_t odd_mask = PARITY_MASK[parity];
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

    const uint8_t parity = compute_parity(P, O);
    const uint64_t odd_mask = PARITY_MASK[parity];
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
// M1-c: Specialized last1..4 + Fastest-First + Stability + ETC + TT IID
// -----------------------------------------------------------------------------
namespace detail {

constexpr uint64_t kCornerMask  = 0x8100000000000081ULL;
constexpr uint64_t kXSquareMask = 0x0042000000004200ULL;
constexpr uint64_t kCSquareMask = 0x4281000000008142ULL;
constexpr uint64_t kEdgeMask    = 0x7E8181818181817EULL;

constexpr std::array<uint64_t, 64> make_adj_corner_masks() noexcept {
    std::array<uint64_t, 64> arr{};
    // Corner a1 (0): X=b2(9), C=b1(1), a2(8)
    arr[9] = arr[1] = arr[8] = 1ULL << 0;
    // Corner h1 (7): X=g2(14), C=g1(6), h2(15)
    arr[14] = arr[6] = arr[15] = 1ULL << 7;
    // Corner a8 (56): X=b7(49), C=a7(48), b8(57)
    arr[49] = arr[48] = arr[57] = 1ULL << 56;
    // Corner h8 (63): X=g7(54), C=h7(55), g8(62)
    arr[54] = arr[55] = arr[62] = 1ULL << 63;
    return arr;
}
inline constexpr std::array<uint64_t, 64> ADJ_CORNER_MASK = make_adj_corner_masks();

inline int last1(uint64_t P, uint64_t O, int sq, uint64_t& nodes) noexcept {
    ++nodes;
    const int diff_base = 2 * bb::popcount(P) - 63;
    if ((O & NEIGHBOR_MASK[sq]) != 0ULL) {
        uint64_t fl = bb::calc_flip(P, O, sq);
        if (fl != 0ULL) {
            return diff_base + 1 + 2 * bb::popcount(fl);
        }
    }
    if ((P & NEIGHBOR_MASK[sq]) != 0ULL) {
        uint64_t fl_o = bb::calc_flip(O, P, sq);
        if (fl_o != 0ULL) {
            return diff_base - 1 - 2 * bb::popcount(fl_o);
        }
    }
    return (diff_base > 0) ? (diff_base + 1) : (diff_base - 1);
}

inline int last2(uint64_t P, uint64_t O, int alpha, int beta,
                 int sq1, int sq2, bool passed, uint64_t& nodes) noexcept {
    ++nodes;
    int best = -65;

    if ((O & NEIGHBOR_MASK[sq1]) != 0ULL) {
        uint64_t fl1 = bb::calc_flip(P, O, sq1);
        if (fl1 != 0ULL) {
            best = -last1(O ^ fl1, P ^ fl1 ^ (1ULL << sq1), sq2, nodes);
            if (best >= beta) return best;
            if (best > alpha) alpha = best;
        }
    }

    if ((O & NEIGHBOR_MASK[sq2]) != 0ULL) {
        uint64_t fl2 = bb::calc_flip(P, O, sq2);
        if (fl2 != 0ULL) {
            int sc = -last1(O ^ fl2, P ^ fl2 ^ (1ULL << sq2), sq1, nodes);
            if (sc > best) best = sc;
            return best;
        }
    }

    if (best > -65) {
        return best;
    }
    if (passed) {
        return final_disc_diff(P, O);
    }
    return -last2(O, P, -beta, -alpha, sq1, sq2, true, nodes);
}

inline int last3(uint64_t P, uint64_t O, int alpha, int beta,
                 int sq1, int sq2, int sq3, bool passed, uint64_t& nodes) noexcept {
    ++nodes;
    int best = -65;

    if ((O & NEIGHBOR_MASK[sq1]) != 0ULL) {
        uint64_t fl1 = bb::calc_flip(P, O, sq1);
        if (fl1 != 0ULL) {
            best = -last2(O ^ fl1, P ^ fl1 ^ (1ULL << sq1), -beta, -alpha, sq2, sq3, false, nodes);
            if (best >= beta) return best;
            if (best > alpha) alpha = best;
        }
    }

    if ((O & NEIGHBOR_MASK[sq2]) != 0ULL) {
        uint64_t fl2 = bb::calc_flip(P, O, sq2);
        if (fl2 != 0ULL) {
            int sc = -last2(O ^ fl2, P ^ fl2 ^ (1ULL << sq2), -beta, -alpha, sq1, sq3, false, nodes);
            if (sc > best) {
                best = sc;
                if (best >= beta) return best;
                if (best > alpha) alpha = best;
            }
        }
    }

    if ((O & NEIGHBOR_MASK[sq3]) != 0ULL) {
        uint64_t fl3 = bb::calc_flip(P, O, sq3);
        if (fl3 != 0ULL) {
            int sc = -last2(O ^ fl3, P ^ fl3 ^ (1ULL << sq3), -beta, -alpha, sq1, sq2, false, nodes);
            if (sc > best) best = sc;
            return best;
        }
    }

    if (best > -65) {
        return best;
    }
    if (passed) {
        return final_disc_diff(P, O);
    }
    return -last3(O, P, -beta, -alpha, sq1, sq2, sq3, true, nodes);
}

inline int last4(uint64_t P, uint64_t O, int alpha, int beta,
                 int sq1, int sq2, int sq3, int sq4,
                 uint8_t parity, bool passed, uint64_t& nodes) noexcept {
    ++nodes;
    int raw[4] = {sq1, sq2, sq3, sq4};
    int ord[4];
    int n_odd = 0;
    int n_even = 4;
    for (int i = 0; i < 4; ++i) {
        if (parity & QUADRANT_BIT[raw[i]]) {
            ord[n_odd++] = raw[i];
        } else {
            ord[--n_even] = raw[i];
        }
    }

    int best = -65;
    for (int i = 0; i < 4; ++i) {
        int sq = ord[i];
        if ((O & NEIGHBOR_MASK[sq]) != 0ULL) {
            uint64_t fl = bb::calc_flip(P, O, sq);
            if (fl != 0ULL) {
                int r0 = ord[(i == 0) ? 1 : 0];
                int r1 = ord[(i <= 1) ? 2 : 1];
                int r2 = ord[(i <= 2) ? 3 : 2];
                int sc = -last3(O ^ fl, P ^ fl ^ (1ULL << sq), -beta, -alpha, r0, r1, r2, false, nodes);
                if (sc > best) {
                    best = sc;
                    if (best >= beta) return best;
                    if (best > alpha) alpha = best;
                }
            }
        }
    }

    if (best > -65) {
        return best;
    }
    if (passed) {
        return final_disc_diff(P, O);
    }
    return -last4(O, P, -beta, -alpha, sq1, sq2, sq3, sq4, parity, true, nodes);
}

inline int dispatch_last_le4(uint64_t P, uint64_t O, int alpha, int beta,
                             uint8_t parity, int empties, uint64_t& nodes) noexcept {
    uint64_t emp = ~(P | O);
    if (empties == 4) {
        int s0 = bb::ctz(emp); emp &= (emp - 1);
        int s1 = bb::ctz(emp); emp &= (emp - 1);
        int s2 = bb::ctz(emp); emp &= (emp - 1);
        int s3 = bb::ctz(emp);
        return last4(P, O, alpha, beta, s0, s1, s2, s3, parity, false, nodes);
    }
    if (empties == 3) {
        int s0 = bb::ctz(emp); emp &= (emp - 1);
        int s1 = bb::ctz(emp); emp &= (emp - 1);
        int s2 = bb::ctz(emp);
        return last3(P, O, alpha, beta, s0, s1, s2, false, nodes);
    }
    if (empties == 2) {
        int s0 = bb::ctz(emp); emp &= (emp - 1);
        int s1 = bb::ctz(emp);
        return last2(P, O, alpha, beta, s0, s1, false, nodes);
    }
    if (empties == 1) {
        return last1(P, O, bb::ctz(emp), nodes);
    }
    ++nodes;
    return final_disc_diff(P, O);
}

inline int potential_mobility(uint64_t opp_discs, uint64_t empty) noexcept {
    const uint64_t no_a = opp_discs & 0xFEFEFEFEFEFEFEFEULL;
    const uint64_t no_h = opp_discs & 0x7F7F7F7F7F7F7F7FULL;
    const uint64_t adj = (no_h << 1) | (no_a >> 1) |
                         (opp_discs << 8) | (opp_discs >> 8) |
                         (no_a << 7) | (no_h >> 7) |
                         (no_h << 9) | (no_a >> 9);
    return bb::popcount(adj & empty);
}

// Fast pure bit-op shallow evaluation strictly for non-TT move ordering.
inline int fast_order_eval(uint64_t P, uint64_t O) noexcept {
    const uint64_t mP = bb::get_moves(P, O);
    const uint64_t mO = bb::get_moves(O, P);
    if (mP == 0ULL && mO == 0ULL) {
        return final_disc_diff(P, O) * 16;
    }
    int score = (bb::popcount(mP) - bb::popcount(mO)) * 10;
    score += (bb::popcount(P & kCornerMask) - bb::popcount(O & kCornerMask)) * 36;
    score += (bb::popcount(P & kEdgeMask) - bb::popcount(O & kEdgeMask)) * 2;
    score += (bb::popcount(P) - bb::popcount(O));

    const uint64_t occ = P | O;
    if (((occ >> 0) & 1ULL) == 0ULL) {
        if ((P >> 9) & 1ULL) score -= 24;
        else if ((O >> 9) & 1ULL) score += 24;
        if ((P >> 1) & 1ULL) score -= 10;
        else if ((O >> 1) & 1ULL) score += 10;
        if ((P >> 8) & 1ULL) score -= 10;
        else if ((O >> 8) & 1ULL) score += 10;
    }
    if (((occ >> 7) & 1ULL) == 0ULL) {
        if ((P >> 14) & 1ULL) score -= 24;
        else if ((O >> 14) & 1ULL) score += 24;
        if ((P >> 6) & 1ULL) score -= 10;
        else if ((O >> 6) & 1ULL) score += 10;
        if ((P >> 15) & 1ULL) score -= 10;
        else if ((O >> 15) & 1ULL) score += 10;
    }
    if (((occ >> 56) & 1ULL) == 0ULL) {
        if ((P >> 49) & 1ULL) score -= 24;
        else if ((O >> 49) & 1ULL) score += 24;
        if ((P >> 48) & 1ULL) score -= 10;
        else if ((O >> 48) & 1ULL) score += 10;
        if ((P >> 57) & 1ULL) score -= 10;
        else if ((O >> 57) & 1ULL) score += 10;
    }
    if (((occ >> 63) & 1ULL) == 0ULL) {
        if ((P >> 54) & 1ULL) score -= 24;
        else if ((O >> 54) & 1ULL) score += 24;
        if ((P >> 55) & 1ULL) score -= 10;
        else if ((O >> 55) & 1ULL) score += 10;
        if ((P >> 62) & 1ULL) score -= 10;
        else if ((O >> 62) & 1ULL) score += 10;
    }
    return score;
}

// Pure non-TT shallow alpha-beta strictly for move ordering at empties >= 16.
inline int shallow_order_ab(uint64_t P, uint64_t O, int depth,
                            int alpha, int beta, uint64_t& nodes) noexcept {
    ++nodes;
    if (depth <= 0) {
        return fast_order_eval(P, O);
    }
    if ((P | O) == ~0ULL) {
        return final_disc_diff(P, O) * 16;
    }
    uint64_t moves = bb::get_moves(P, O);
    if (moves == 0ULL) {
        if (bb::get_moves(O, P) == 0ULL) {
            return final_disc_diff(P, O) * 16;
        }
        return -shallow_order_ab(O, P, depth - 1, -beta, -alpha, nodes);
    }

    uint64_t phases[2] = {moves & kCornerMask, moves & ~kCornerMask};
    int best = -30000;
    for (int phase = 0; phase < 2; ++phase) {
        uint64_t m = phases[phase];
        while (m) {
            int sq = bb::ctz(m);
            m &= (m - 1);
            uint64_t fl = bb::calc_flip(P, O, sq);
            uint64_t cP = O ^ fl;
            int sc = (cP == 0ULL) ? (64 * 16) : -shallow_order_ab(
                cP, P ^ fl ^ (1ULL << sq), depth - 1, -beta, -alpha, nodes
            );
            if (sc > best) {
                best = sc;
                if (best > alpha) {
                    alpha = best;
                    if (alpha >= beta) return best;
                }
            }
        }
    }
    return best;
}

inline int solve_endgame_no_tt(uint64_t P, uint64_t O, int alpha, int beta,
                               uint8_t parity, int empties, uint64_t& nodes) noexcept {
    if (empties <= 4) {
        return dispatch_last_le4(P, O, alpha, beta, parity, empties, nodes);
    }

    ++nodes;
    uint64_t moves = bb::get_moves(P, O);
    if (moves == 0ULL) {
        if (bb::get_moves(O, P) == 0ULL) {
            return final_disc_diff(P, O);
        }
        return -solve_endgame_no_tt(O, P, -beta, -alpha, parity, empties, nodes);
    }

    // empties == 7..9: lightweight 1-ply Fastest-First (no TT writes!)
    if (empties >= 7 && (moves & (moves - 1)) != 0ULL) {
        struct Entry79 {
            uint64_t cP;
            uint64_t cO;
            int key_score;
            uint8_t sq;
        };
        Entry79 list[32];
        int n = 0;
        uint64_t m = moves;
        while (m) {
            int sq = bb::ctz(m);
            m &= (m - 1);
            uint64_t fl = bb::calc_flip(P, O, sq);
            uint64_t cP = O ^ fl;
            if (cP == 0ULL) {
                if (64 >= beta) return 64;
                list[n++] = Entry79{0ULL, P ^ fl ^ (1ULL << sq), -100000, static_cast<uint8_t>(sq)};
                continue;
            }
            uint64_t cO = P ^ fl ^ (1ULL << sq);
            uint64_t opp_moves = bb::get_moves(cP, cO);
            int key_score = bb::popcount(opp_moves) * 16;
            if (opp_moves == 0ULL) key_score -= 32;
            if (opp_moves & kCornerMask) key_score += 32;
            if (parity & QUADRANT_BIT[sq]) key_score -= 12;
            uint64_t sq_bit = 1ULL << sq;
            if (sq_bit & kCornerMask) key_score -= 24;
            else if (sq_bit & kXSquareMask) key_score += 8;
            list[n++] = Entry79{cP, cO, key_score, static_cast<uint8_t>(sq)};
        }

        int best = -65;
        for (int i = 0; i < n; ++i) {
            int best_idx = i;
            for (int j = i + 1; j < n; ++j) {
                if (list[j].key_score < list[best_idx].key_score) best_idx = j;
            }
            if (best_idx != i) std::swap(list[i], list[best_idx]);
            int sc = (list[i].cP == 0ULL) ? 64 : -solve_endgame_no_tt(
                list[i].cP, list[i].cO, -beta, -alpha,
                static_cast<uint8_t>(parity ^ QUADRANT_BIT[list[i].sq]),
                empties - 1, nodes
            );
            if (sc > best) {
                best = sc;
                if (best > alpha) {
                    alpha = best;
                    if (alpha >= beta) return best;
                }
            }
        }
        return best;
    }

    // empties == 5..6 (or single move at 7): fast PARITY_MASK loop
    const uint64_t odd_mask = PARITY_MASK[parity];
    uint64_t phases[2] = {moves & odd_mask, moves & ~odd_mask};
    int best = -65;
    for (int phase = 0; phase < 2; ++phase) {
        uint64_t m = phases[phase];
        while (m) {
            int sq = bb::ctz(m);
            m &= (m - 1);
            uint64_t fl = bb::calc_flip(P, O, sq);
            uint64_t cP = O ^ fl;
            int sc = (cP == 0ULL) ? 64 : -solve_endgame_no_tt(
                cP, P ^ fl ^ (1ULL << sq),
                -beta, -alpha,
                static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]),
                empties - 1,
                nodes
            );
            if (sc > best) {
                best = sc;
                if (best > alpha) {
                    alpha = best;
                    if (alpha >= beta) return best;
                }
            }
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
        return detail::solve_endgame_no_tt(P, O, alpha, beta, parity, empties, nodes);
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

    int stab_score = 0;
    if (stability_cutoff(P, O, alpha, beta, stab_score)) {
        return stab_score;
    }

    const int a0 = alpha;
    const int b0 = beta;
    int best = -65;
    uint8_t best_sq = MOVE_NONE;

    auto try_child = [&](int sq, uint64_t cP, uint64_t cO) -> bool {
        if (cP == 0ULL) {
            best = 64;
            best_sq = static_cast<uint8_t>(sq);
            return (64 >= beta);
        }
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

    auto try_move = [&](int sq) -> bool {
        uint64_t fl = bb::calc_flip(P, O, sq);
        return try_child(sq, O ^ fl, P ^ fl ^ (1ULL << sq));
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
        if ((moves & (moves - 1)) == 0ULL) {
            try_move(bb::ctz(moves));
        } else {
            struct MoveEntry {
                uint64_t cP;
                uint64_t cO;
                uint64_t key;
                int key_score;
                int etc_bonus;
                uint8_t sq;
            };
            MoveEntry list[32];
            int n = 0;

            // Pass 1: generate children, check wipeout, prefetch TT (empties >= 12)
            uint64_t m = moves;
            while (m) {
                int sq = bb::ctz(m);
                m &= (m - 1);
                uint64_t fl = bb::calc_flip(P, O, sq);
                uint64_t cP = O ^ fl;
                if (cP == 0ULL) {
                    best = 64;
                    best_sq = static_cast<uint8_t>(sq);
                    if (64 >= beta) {
                        tt.store(key, static_cast<uint8_t>(empties), true, 0,
                                 64, 64, best_sq, gen);
                        return 64;
                    }
                    continue;
                }
                uint64_t cO = P ^ fl ^ (1ULL << sq);
                uint64_t c_key = 0ULL;
                if (empties >= 12) {
                    c_key = hash_board(cP, cO);
                    tt.prefetch(c_key);
                }
                list[n++] = MoveEntry{cP, cO, c_key, 0, 0, static_cast<uint8_t>(sq)};
            }

            // Pass 2: ETC BEFORE child get_moves (empties >= 12)
            if (empties >= 12) {
                for (int i = 0; i < n; ++i) {
                    TTData c_td{};
                    if (tt.probe(list[i].key, c_td) &&
                        c_td.is_exact && c_td.mpc_level == 0 &&
                        c_td.depth >= empties - 1) {
                        if (c_td.score_hi <= 64) {
                            int lb = -static_cast<int>(c_td.score_hi);
                            if (lb >= beta) {
                                tt.store(key, static_cast<uint8_t>(empties), true, 0,
                                         static_cast<int16_t>(lb),
                                         static_cast<int16_t>(SCORE_INF),
                                         list[i].sq, gen);
                                return lb;
                            }
                            list[i].etc_bonus = (64 - c_td.score_hi) * 6;
                        }
                        if (c_td.score_lo >= -64) {
                            int ub = -static_cast<int>(c_td.score_lo);
                            if (ub <= alpha) {
                                if (ub > best) {
                                    best = ub;
                                    best_sq = list[i].sq;
                                }
                                list[i] = list[--n];
                                --i;
                                continue;
                            }
                        }
                    }
                }
            }

            // Pass 3: Fastest-First scoring (1-ply mobility at <=15, shallow_order_ab at >=16)
            const uint64_t occ = P | O;
            for (int i = 0; i < n; ++i) {
                const uint64_t cP = list[i].cP;
                const uint64_t cO = list[i].cO;
                const int sq = list[i].sq;
                const uint64_t sq_bit = 1ULL << sq;
                const uint64_t opp_moves = bb::get_moves(cP, cO);
                const int opp_mob = bb::popcount(opp_moves) +
                                    bb::popcount(opp_moves & detail::kCornerMask);

                int key_score;
                if (empties <= 15) {
                    key_score = opp_mob * 24 - list[i].etc_bonus;
                    if (opp_moves == 0ULL) key_score -= 64;
                    if (parity & QUADRANT_BIT[sq]) key_score -= 16;
                    if (sq_bit & detail::kCornerMask) {
                        key_score -= 36;
                    } else if ((occ & detail::ADJ_CORNER_MASK[sq]) == 0ULL) {
                        if (sq_bit & detail::kXSquareMask) key_score += 20;
                        else if (sq_bit & detail::kCSquareMask) key_score += 8;
                    }
                } else {
                    int d_ord = (empties >= 26) ? 3 : ((empties >= 20) ? 2 : 1);
                    int child_ord = detail::shallow_order_ab(cP, cO, d_ord, -30000, 30000, nodes);
                    key_score = opp_mob * 24 + (child_ord / 2) - list[i].etc_bonus;
                    if (opp_moves == 0ULL) key_score -= 64;
                    if (parity & QUADRANT_BIT[sq]) key_score -= 16;
                    if (sq_bit & detail::kCornerMask) {
                        key_score -= 40;
                    } else if ((occ & detail::ADJ_CORNER_MASK[sq]) == 0ULL) {
                        if (sq_bit & detail::kXSquareMask) key_score += 24;
                        else if (sq_bit & detail::kCSquareMask) key_score += 10;
                    }
                }
                list[i].key_score = key_score;
            }

            // Selection-on-demand (lowest key_score first)
            for (int i = 0; i < n; ++i) {
                int best_idx = i;
                for (int j = i + 1; j < n; ++j) {
                    if (list[j].key_score < list[best_idx].key_score) {
                        best_idx = j;
                    }
                }
                if (best_idx != i) {
                    std::swap(list[i], list[best_idx]);
                }
                if (try_child(list[i].sq, list[i].cP, list[i].cO)) {
                    break;
                }
            }
        }
    }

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

    auto try_child = [&](int sq, uint64_t cP, uint64_t cO) -> bool {
        if (cP == 0ULL) {
            best = 64;
            best_sq = static_cast<uint8_t>(sq);
            return (64 >= beta);
        }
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

    auto try_move = [&](int sq) -> bool {
        uint64_t fl = bb::calc_flip(P, O, sq);
        return try_child(sq, O ^ fl, P ^ fl ^ (1ULL << sq));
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
        if ((moves & (moves - 1)) == 0ULL) {
            try_move(bb::ctz(moves));
        } else {
            struct MoveEntry {
                uint64_t cP;
                uint64_t cO;
                uint64_t key;
                int key_score;
                int etc_bonus;
                uint8_t sq;
            };
            MoveEntry list[32];
            int n = 0;

            uint64_t m = moves;
            while (m) {
                int sq = bb::ctz(m);
                m &= (m - 1);
                uint64_t fl = bb::calc_flip(P, O, sq);
                uint64_t cP = O ^ fl;
                if (cP == 0ULL) {
                    best = 64;
                    best_sq = static_cast<uint8_t>(sq);
                    out_best_move = static_cast<int>(best_sq);
                    if (64 >= beta) {
                        if (empties >= 10) {
                            tt.store(key, static_cast<uint8_t>(empties), true, 0,
                                     64, 64, best_sq, gen);
                        }
                        return 64;
                    }
                    continue;
                }
                uint64_t cO = P ^ fl ^ (1ULL << sq);
                uint64_t c_key = 0ULL;
                if (empties >= 12) {
                    c_key = hash_board(cP, cO);
                    tt.prefetch(c_key);
                }
                list[n++] = MoveEntry{cP, cO, c_key, 0, 0, static_cast<uint8_t>(sq)};
            }

            if (empties >= 12) {
                for (int i = 0; i < n; ++i) {
                    TTData c_td{};
                    if (tt.probe(list[i].key, c_td) &&
                        c_td.is_exact && c_td.mpc_level == 0 &&
                        c_td.depth >= empties - 1) {
                        if (c_td.score_hi <= 64) {
                            int lb = -static_cast<int>(c_td.score_hi);
                            if (lb >= beta) {
                                out_best_move = static_cast<int>(list[i].sq);
                                tt.store(key, static_cast<uint8_t>(empties), true, 0,
                                         static_cast<int16_t>(lb),
                                         static_cast<int16_t>(SCORE_INF),
                                         list[i].sq, gen);
                                return lb;
                            }
                            list[i].etc_bonus = (64 - c_td.score_hi) * 6;
                        }
                        if (c_td.score_lo >= -64) {
                            int ub = -static_cast<int>(c_td.score_lo);
                            if (ub <= alpha) {
                                if (ub > best) {
                                    best = ub;
                                    best_sq = list[i].sq;
                                }
                                list[i] = list[--n];
                                --i;
                                continue;
                            }
                        }
                    }
                }
            }

            const uint64_t occ = P | O;
            for (int i = 0; i < n; ++i) {
                const uint64_t cP = list[i].cP;
                const uint64_t cO = list[i].cO;
                const int sq = list[i].sq;
                const uint64_t sq_bit = 1ULL << sq;
                const uint64_t opp_moves = bb::get_moves(cP, cO);
                const int opp_mob = bb::popcount(opp_moves) +
                                    bb::popcount(opp_moves & kCornerMask);

                int key_score;
                if (empties <= 15) {
                    key_score = opp_mob * 24 - list[i].etc_bonus;
                } else {
                    int d_ord = (empties >= 26) ? 3 : ((empties >= 20) ? 2 : 1);
                    int child_ord = shallow_order_ab(cP, cO, d_ord, -30000, 30000, nodes);
                    key_score = opp_mob * 24 + (child_ord / 2) - list[i].etc_bonus;
                }
                if (opp_moves == 0ULL) key_score -= 64;
                if (parity & QUADRANT_BIT[sq]) key_score -= 16;
                if (sq_bit & kCornerMask) {
                    key_score -= 40;
                } else if ((occ & ADJ_CORNER_MASK[sq]) == 0ULL) {
                    if (sq_bit & kXSquareMask) key_score += 24;
                    else if (sq_bit & kCSquareMask) key_score += 10;
                }
                list[i].key_score = key_score;
            }

            for (int i = 0; i < n; ++i) {
                int best_idx = i;
                for (int j = i + 1; j < n; ++j) {
                    if (list[j].key_score < list[best_idx].key_score) {
                        best_idx = j;
                    }
                }
                if (best_idx != i) {
                    std::swap(list[i], list[best_idx]);
                }
                if (try_child(list[i].sq, list[i].cP, list[i].cO)) {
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

// -----------------------------------------------------------------------------
// E2-2A: 10..13-empty Thread-Local Endgame TT (16,384 entries x 16 B = 256 KiB)
// Avoids shared-TT atomic contention at high-throughput endgame leaves (10..13e).
// -----------------------------------------------------------------------------
struct alignas(16) LocalTTEntry {
    uint64_t key       = 0ULL;
    int8_t   lo        = -65;
    int8_t   hi        = 65;
    uint8_t  depth     = 0;
    uint8_t  best_move = MOVE_NONE;
    uint8_t  gen       = 0;
    uint8_t  pad[3]{};
};
static_assert(sizeof(LocalTTEntry) == 16, "LocalTTEntry must be 16 bytes");

class alignas(64) LocalEndgameTT {
public:
    static constexpr size_t kEntries = 16384u;
    static constexpr size_t kMask    = kEntries - 1u;

    LocalEndgameTT() noexcept { clear(); }

    void clear() noexcept {
        for (auto& e : table_) {
            e.key       = 0ULL;
            e.lo        = -65;
            e.hi        = 65;
            e.depth     = 0u;
            e.best_move = MOVE_NONE;
            e.gen       = 0u;
        }
    }

    void new_search() noexcept {
        if (++gen_ == 0u) {
            clear();
            gen_ = 1u;
        }
    }

    void prefetch(uint64_t key) const noexcept {
        __builtin_prefetch(&table_[static_cast<size_t>((key >> 1) & kMask)], 0, 3);
    }

    bool probe(uint64_t key, int empties, int& lo, int& hi, uint8_t& best_m) const noexcept {
        const LocalTTEntry& e = table_[static_cast<size_t>((key >> 1) & kMask)];
        if (e.key != key || e.gen != gen_) {
            return false;
        }
        best_m = e.best_move;
        if (e.depth >= static_cast<uint8_t>(empties)) {
            lo = static_cast<int>(e.lo);
            hi = static_cast<int>(e.hi);
            return true;
        }
        lo = -65;
        hi = 65;
        return false;
    }

    void store(uint64_t key, int empties, int lo, int hi, uint8_t best_m) noexcept {
        LocalTTEntry& e = table_[static_cast<size_t>((key >> 1) & kMask)];
        const uint8_t d   = static_cast<uint8_t>(std::clamp(empties, 0, 64));
        const int8_t  lo8 = static_cast<int8_t>(std::clamp(lo, -65, 65));
        const int8_t  hi8 = static_cast<int8_t>(std::clamp(hi, -65, 65));

        if (e.key == key && e.gen == gen_ && e.depth == d) {
            int8_t nlo = std::max(e.lo, lo8);
            int8_t nhi = std::min(e.hi, hi8);
            if (nlo > nhi) {
                nlo = lo8;
                nhi = hi8;
            }
            e.lo = nlo;
            e.hi = nhi;
            if (best_m < 64 && (e.best_move >= 64 || lo > -65)) {
                e.best_move = best_m;
            }
            return;
        }

        e.key       = key;
        e.lo        = lo8;
        e.hi        = hi8;
        e.depth     = d;
        e.best_move = (best_m < 64) ? best_m : MOVE_NONE;
        e.gen       = gen_;
    }

private:
    std::array<LocalTTEntry, kEntries> table_{};
    uint8_t gen_ = 1u;
};

// -----------------------------------------------------------------------------
// M1-d: Abort-aware exact endgame solver + 4-thread Lazy SMP NWS driver
// -----------------------------------------------------------------------------
struct AbortGuard {
    std::atomic<bool>* stop = nullptr;
    bool has_deadline = false;
    std::chrono::steady_clock::time_point deadline{};
    bool is_main = true;

    bool check(uint64_t nodes) const noexcept {
        if (!stop || (nodes & 1023ULL) != 0ULL) return false;
        if (stop->load(std::memory_order_relaxed)) return true;
        if (is_main && has_deadline && std::chrono::steady_clock::now() >= deadline) {
            stop->store(true, std::memory_order_relaxed);
            return true;
        }
        return false;
    }
};

namespace detail {

inline int solve_endgame_no_tt_abort(uint64_t P, uint64_t O, int alpha, int beta,
                                     uint8_t parity, int empties, uint64_t& nodes,
                                     const AbortGuard& abort) noexcept {
    if (empties <= 4) {
        return dispatch_last_le4(P, O, alpha, beta, parity, empties, nodes);
    }
    if (abort.check(nodes)) return SCORE_ABORT;

    ++nodes;
    uint64_t moves = bb::get_moves(P, O);
    if (moves == 0ULL) {
        if (bb::get_moves(O, P) == 0ULL) {
            return final_disc_diff(P, O);
        }
        return -solve_endgame_no_tt_abort(O, P, -beta, -alpha, parity, empties, nodes, abort);
    }

    if (empties >= 7 && (moves & (moves - 1)) != 0ULL) {
        struct Entry79 {
            uint64_t cP;
            uint64_t cO;
            int key_score;
            uint8_t sq;
        };
        Entry79 list[32];
        int n = 0;
        uint64_t m = moves;
        while (m) {
            int sq = bb::ctz(m);
            m &= (m - 1);
            uint64_t fl = bb::calc_flip(P, O, sq);
            uint64_t cP = O ^ fl;
            if (cP == 0ULL) {
                if (64 >= beta) return 64;
                list[n++] = Entry79{0ULL, P ^ fl ^ (1ULL << sq), -100000, static_cast<uint8_t>(sq)};
                continue;
            }
            uint64_t cO = P ^ fl ^ (1ULL << sq);
            uint64_t opp_moves = bb::get_moves(cP, cO);
            int key_score = bb::popcount(opp_moves) * 16;
            if (opp_moves == 0ULL) key_score -= 32;
            if (opp_moves & kCornerMask) key_score += 32;
            if (parity & QUADRANT_BIT[sq]) key_score -= 12;
            uint64_t sq_bit = 1ULL << sq;
            if (sq_bit & kCornerMask) key_score -= 24;
            else if (sq_bit & kXSquareMask) key_score += 8;
            list[n++] = Entry79{cP, cO, key_score, static_cast<uint8_t>(sq)};
        }

        int best = -65;
        for (int i = 0; i < n; ++i) {
            int best_idx = i;
            for (int j = i + 1; j < n; ++j) {
                if (list[j].key_score < list[best_idx].key_score) best_idx = j;
            }
            if (best_idx != i) std::swap(list[i], list[best_idx]);
            int sc = (list[i].cP == 0ULL) ? 64 : -solve_endgame_no_tt_abort(
                list[i].cP, list[i].cO, -beta, -alpha,
                static_cast<uint8_t>(parity ^ QUADRANT_BIT[list[i].sq]),
                empties - 1, nodes, abort
            );
            if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
            if (sc > best) {
                best = sc;
                if (best > alpha) {
                    alpha = best;
                    if (alpha >= beta) return best;
                }
            }
        }
        return best;
    }

    const uint64_t odd_mask = PARITY_MASK[parity];
    uint64_t phases[2] = {moves & odd_mask, moves & ~odd_mask};
    int best = -65;
    for (int phase = 0; phase < 2; ++phase) {
        uint64_t m = phases[phase];
        while (m) {
            int sq = bb::ctz(m);
            m &= (m - 1);
            uint64_t fl = bb::calc_flip(P, O, sq);
            uint64_t cP = O ^ fl;
            int sc = (cP == 0ULL) ? 64 : -solve_endgame_no_tt_abort(
                cP, P ^ fl ^ (1ULL << sq),
                -beta, -alpha,
                static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]),
                empties - 1, nodes, abort
            );
            if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
            if (sc > best) {
                best = sc;
                if (best > alpha) {
                    alpha = best;
                    if (alpha >= beta) return best;
                }
            }
        }
    }
    return best;
}

struct EndgameMoveEntry {
    uint64_t cP;
    uint64_t cO;
    uint64_t key;
    int key_score;
    int etc_bonus;
    uint8_t sq;
};

inline void score_endgame_moves_abort(EndgameMoveEntry list[32], int n,
                                      uint64_t P, uint64_t O, uint8_t parity,
                                      int empties, uint64_t& nodes, int tid,
                                      const eval::EndgameMoEval* mo_eval) noexcept {
    const uint64_t occ = P | O;
    for (int i = 0; i < n; ++i) {
        const uint64_t cP = list[i].cP;
        const uint64_t cO = list[i].cO;
        const int sq = list[i].sq;
        const uint64_t sq_bit = 1ULL << sq;
        const uint64_t opp_moves = bb::get_moves(cP, cO);
        const int opp_mob = bb::popcount(opp_moves) +
                            bb::popcount(opp_moves & kCornerMask);

        int key_score;
        if (empties <= 15) {
            key_score = opp_mob * 24 - list[i].etc_bonus;
        } else if (mo_eval != nullptr) {
            int32_t opp_eval = 0;
            if (empties >= 22) {
                if (opp_moves == 0ULL) {
                    opp_eval = (bb::get_moves(cO, cP) == 0ULL)
                        ? (final_disc_diff(cP, cO) * SCORE_UNIT)
                        : -mo_eval->evaluate(cO, cP, empties - 1);
                } else {
                    int32_t best_opp = -SCORE_INF;
                    uint64_t om = opp_moves;
                    while (om) {
                        const int osq = bb::ctz(om);
                        om &= (om - 1);
                        const uint64_t ofl = bb::calc_flip(cP, cO, osq);
                        const uint64_t gcP = cO ^ ofl;
                        int32_t sc_o;
                        if (gcP == 0ULL) {
                            sc_o = SCORE_MAX;
                        } else {
                            const uint64_t gcO = cP ^ ofl ^ (1ULL << osq);
                            sc_o = -mo_eval->evaluate(gcP, gcO, empties - 2);
                        }
                        if (sc_o > best_opp) best_opp = sc_o;
                    }
                    opp_eval = best_opp;
                }
            } else {
                opp_eval = mo_eval->evaluate(cP, cO, empties - 1);
            }
            key_score = opp_mob * 24 + (opp_eval >> 4) - list[i].etc_bonus;
        } else {
            int d_ord = (empties >= 26) ? 3 : ((empties >= 20) ? 2 : 1);
            int child_ord = shallow_order_ab(cP, cO, d_ord, -30000, 30000, nodes);
            key_score = opp_mob * 24 + (child_ord / 2) - list[i].etc_bonus;
        }

        if (opp_moves == 0ULL) key_score -= 64;
        if (parity & QUADRANT_BIT[sq]) key_score -= 16;
        if (sq_bit & kCornerMask) {
            key_score -= 40;
        } else if ((occ & ADJ_CORNER_MASK[sq]) == 0ULL) {
            if (sq_bit & kXSquareMask) key_score += 24;
            else if (sq_bit & kCSquareMask) key_score += 10;
        }
        if (tid > 0) {
            key_score += ((sq * 7 + tid * 13) & 7);
        }
        list[i].key_score = key_score;
    }
}

inline int solve_endgame_tt_abort(uint64_t P, uint64_t O, int alpha, int beta,
                                  uint8_t parity, int empties,
                                  TranspositionTable& tt, uint8_t gen,
                                  uint64_t& nodes, const AbortGuard& abort,
                                  int tid = 0,
                                  LocalEndgameTT* local_tt = nullptr,
                                  const eval::EndgameMoEval* mo_eval = nullptr) noexcept {
    if (empties < 10) {
        return solve_endgame_no_tt_abort(P, O, alpha, beta, parity, empties, nodes, abort);
    }
    if (abort.check(nodes)) return SCORE_ABORT;

    ++nodes;
    uint64_t moves = bb::get_moves(P, O);
    if (moves == 0ULL) {
        if (bb::get_moves(O, P) == 0ULL) {
            return final_disc_diff(P, O);
        }
        int sc = solve_endgame_tt_abort(O, P, -beta, -alpha, parity, empties, tt, gen,
                                        nodes, abort, tid, local_tt, mo_eval);
        if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
        return -sc;
    }

    const uint64_t key = hash_board(P, O);
    const bool use_local = (local_tt != nullptr && empties <= 13);
    uint8_t tt_m1 = MOVE_NONE;
    uint8_t tt_m2 = MOVE_NONE;

    if (use_local) {
        int l_lo = -65, l_hi = 65;
        if (local_tt->probe(key, empties, l_lo, l_hi, tt_m1)) {
            if (l_lo > -65 && l_lo >= beta) return l_lo;
            if (l_hi < 65  && l_hi <= alpha) return l_hi;
            if (l_lo > -65 && l_hi < 65 && l_lo == l_hi) return l_lo;
            if (l_lo > alpha) alpha = l_lo;
            if (l_hi < beta)  beta  = l_hi;
            if (alpha >= beta) return (l_lo > -65) ? l_lo : l_hi;
        }
    } else {
        TTData td{};
        if (tt.probe(key, td)) {
            if (empties > 18 || td.is_exact || td.depth >= 4) {
                tt_m1 = td.best_move;
                tt_m2 = td.second_move;
            }
            if (td.is_exact && td.mpc_level == 0 && td.depth >= empties) {
                if (td.score_lo >= beta) return td.score_lo;
                if (td.score_hi <= alpha) return td.score_hi;
                if (td.score_lo == td.score_hi) return td.score_lo;
                if (td.score_lo > alpha) alpha = td.score_lo;
                if (td.score_hi < beta) beta = td.score_hi;
                if (alpha >= beta) return td.score_lo;
            }
        }
    }

    int stab_score = 0;
    if (stability_cutoff(P, O, alpha, beta, stab_score)) {
        return stab_score;
    }

    const int a0 = alpha;
    const int b0 = beta;
    int best = -65;
    uint8_t best_sq = MOVE_NONE;
    bool aborted = false;
    const int child_emp = empties - 1;

    auto prefetch_child = [&](uint64_t c_key) noexcept {
        if (local_tt != nullptr && child_emp >= 10 && child_emp <= 13) {
            local_tt->prefetch(c_key);
        } else if (child_emp >= 10) {
            tt.prefetch(c_key);
        }
    };

    auto store_here = [&](int lo_v, int hi_v, uint8_t mv) noexcept {
        if (use_local) {
            local_tt->store(key, empties, lo_v, hi_v, mv);
        } else {
            int16_t s_lo = (lo_v > -65) ? static_cast<int16_t>(lo_v) : static_cast<int16_t>(-SCORE_INF);
            int16_t s_hi = (hi_v < 65)  ? static_cast<int16_t>(hi_v) : static_cast<int16_t>(SCORE_INF);
            tt.store(key, static_cast<uint8_t>(empties), true, 0, s_lo, s_hi, mv, gen);
        }
    };

    auto try_child = [&](int sq, uint64_t cP, uint64_t cO) -> bool {
        if (cP == 0ULL) {
            best = 64;
            best_sq = static_cast<uint8_t>(sq);
            return (64 >= beta);
        }
        if (child_emp >= 10) {
            prefetch_child(hash_board(cP, cO));
        }
        int sc = solve_endgame_tt_abort(
            cP, cO, -beta, -alpha,
            static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]),
            child_emp, tt, gen, nodes, abort, tid, local_tt, mo_eval
        );
        if (std::abs(sc) >= SCORE_ABORT) {
            aborted = true;
            return true;
        }
        sc = -sc;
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

    auto try_move = [&](int sq) -> bool {
        uint64_t fl = bb::calc_flip(P, O, sq);
        return try_child(sq, O ^ fl, P ^ fl ^ (1ULL << sq));
    };

    bool cutoff = false;
    if (tt_m1 < 64 && ((moves >> tt_m1) & 1ULL)) {
        moves &= ~(1ULL << tt_m1);
        cutoff = try_move(tt_m1);
        if (aborted) return SCORE_ABORT;
    }
    if (!cutoff && tt_m2 < 64 && ((moves >> tt_m2) & 1ULL)) {
        moves &= ~(1ULL << tt_m2);
        cutoff = try_move(tt_m2);
        if (aborted) return SCORE_ABORT;
    }

    if (!cutoff && moves != 0ULL) {
        if ((moves & (moves - 1)) == 0ULL) {
            try_move(bb::ctz(moves));
            if (aborted) return SCORE_ABORT;
        } else {
            EndgameMoveEntry list[32];
            int n = 0;

            uint64_t m = moves;
            while (m) {
                int sq = bb::ctz(m);
                m &= (m - 1);
                uint64_t fl = bb::calc_flip(P, O, sq);
                uint64_t cP = O ^ fl;
                if (cP == 0ULL) {
                    best = 64;
                    best_sq = static_cast<uint8_t>(sq);
                    if (64 >= beta) {
                        store_here(64, 64, best_sq);
                        return 64;
                    }
                    continue;
                }
                uint64_t cO = P ^ fl ^ (1ULL << sq);
                uint64_t c_key = 0ULL;
                if (empties >= 12) {
                    c_key = hash_board(cP, cO);
                    prefetch_child(c_key);
                }
                list[n++] = EndgameMoveEntry{cP, cO, c_key, 0, 0, static_cast<uint8_t>(sq)};
            }

            if (empties >= 12) {
                for (int i = 0; i < n; ++i) {
                    int c_lo = -65, c_hi = 65;
                    bool c_exact = false;
                    if (local_tt != nullptr && child_emp <= 13) {
                        uint8_t dummy_m = MOVE_NONE;
                        c_exact = local_tt->probe(list[i].key, child_emp, c_lo, c_hi, dummy_m);
                    } else {
                        TTData c_td{};
                        if (tt.probe(list[i].key, c_td) &&
                            c_td.is_exact && c_td.mpc_level == 0 &&
                            c_td.depth >= child_emp) {
                            c_exact = true;
                            c_lo = (c_td.score_lo >= -64) ? static_cast<int>(c_td.score_lo) : -65;
                            c_hi = (c_td.score_hi <= 64)  ? static_cast<int>(c_td.score_hi) : 65;
                        }
                    }
                    if (c_exact) {
                        if (c_hi <= 64) {
                            int lb = -c_hi;
                            if (lb >= beta) {
                                store_here(lb, 65, list[i].sq);
                                return lb;
                            }
                            list[i].etc_bonus = (64 - c_hi) * 6;
                        }
                        if (c_lo >= -64) {
                            int ub = -c_lo;
                            if (ub <= alpha) {
                                if (ub > best) {
                                    best = ub;
                                    best_sq = list[i].sq;
                                }
                                list[i] = list[--n];
                                --i;
                                continue;
                            }
                        }
                    }
                }
            }

            score_endgame_moves_abort(list, n, P, O, parity, empties, nodes, tid, mo_eval);

            for (int i = 0; i < n; ++i) {
                int best_idx = i;
                for (int j = i + 1; j < n; ++j) {
                    if (list[j].key_score < list[best_idx].key_score) {
                        best_idx = j;
                    }
                }
                if (best_idx != i) {
                    std::swap(list[i], list[best_idx]);
                }
                if (try_child(list[i].sq, list[i].cP, list[i].cO)) {
                    if (aborted) return SCORE_ABORT;
                    break;
                }
            }
        }
    }

    if (aborted) return SCORE_ABORT;

    store_here((best > a0) ? best : -65, (best < b0) ? best : 65, best_sq);
    return best;
}

inline int solve_endgame_root_window_abort(uint64_t P, uint64_t O, int alpha, int beta,
                                           uint8_t parity, int empties,
                                           TranspositionTable& tt, uint8_t gen,
                                           int& out_best_move, uint64_t& nodes,
                                           const AbortGuard& abort, int tid = 0,
                                           LocalEndgameTT* local_tt = nullptr,
                                           const eval::EndgameMoEval* mo_eval = nullptr) noexcept {
    if (abort.check(nodes)) return SCORE_ABORT;
    ++nodes;
    uint64_t moves = bb::get_moves(P, O);
    const uint64_t key = hash_board(P, O);
    const bool use_local = (local_tt != nullptr && empties >= 10 && empties <= 13);
    uint8_t tt_m1 = MOVE_NONE;
    uint8_t tt_m2 = MOVE_NONE;
    if (use_local) {
        int l_lo = -65, l_hi = 65;
        (void)local_tt->probe(key, empties, l_lo, l_hi, tt_m1);
    } else if (empties >= 10) {
        TTData td{};
        if (tt.probe(key, td)) {
            tt_m1 = td.best_move;
            tt_m2 = td.second_move;
        }
    }

    const int a0 = alpha;
    const int b0 = beta;
    int best = -65;
    uint8_t best_sq = MOVE_NONE;
    bool aborted = false;
    const int child_emp = empties - 1;

    auto prefetch_child = [&](uint64_t c_key) noexcept {
        if (local_tt != nullptr && child_emp >= 10 && child_emp <= 13) {
            local_tt->prefetch(c_key);
        } else if (child_emp >= 10) {
            tt.prefetch(c_key);
        }
    };

    auto store_here = [&](int lo_v, int hi_v, uint8_t mv) noexcept {
        if (empties < 10) return;
        if (use_local) {
            local_tt->store(key, empties, lo_v, hi_v, mv);
        } else {
            int16_t s_lo = (lo_v > -65) ? static_cast<int16_t>(lo_v) : static_cast<int16_t>(-SCORE_INF);
            int16_t s_hi = (hi_v < 65)  ? static_cast<int16_t>(hi_v) : static_cast<int16_t>(SCORE_INF);
            tt.store(key, static_cast<uint8_t>(empties), true, 0, s_lo, s_hi, mv, gen);
        }
    };

    auto try_child = [&](int sq, uint64_t cP, uint64_t cO) -> bool {
        if (cP == 0ULL) {
            best = 64;
            best_sq = static_cast<uint8_t>(sq);
            return (64 >= beta);
        }
        if (child_emp >= 10) {
            prefetch_child(hash_board(cP, cO));
        }
        int sc = solve_endgame_tt_abort(
            cP, cO, -beta, -alpha,
            static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]),
            child_emp, tt, gen, nodes, abort, tid, local_tt, mo_eval
        );
        if (std::abs(sc) >= SCORE_ABORT) {
            aborted = true;
            return true;
        }
        sc = -sc;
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

    auto try_move = [&](int sq) -> bool {
        uint64_t fl = bb::calc_flip(P, O, sq);
        return try_child(sq, O ^ fl, P ^ fl ^ (1ULL << sq));
    };

    bool cutoff = false;
    if (tt_m1 < 64 && ((moves >> tt_m1) & 1ULL)) {
        moves &= ~(1ULL << tt_m1);
        cutoff = try_move(tt_m1);
        if (aborted) return SCORE_ABORT;
    }
    if (!cutoff && tt_m2 < 64 && ((moves >> tt_m2) & 1ULL)) {
        moves &= ~(1ULL << tt_m2);
        cutoff = try_move(tt_m2);
        if (aborted) return SCORE_ABORT;
    }

    if (!cutoff && moves != 0ULL) {
        if ((moves & (moves - 1)) == 0ULL) {
            try_move(bb::ctz(moves));
            if (aborted) return SCORE_ABORT;
        } else {
            EndgameMoveEntry list[32];
            int n = 0;

            uint64_t m = moves;
            while (m) {
                int sq = bb::ctz(m);
                m &= (m - 1);
                uint64_t fl = bb::calc_flip(P, O, sq);
                uint64_t cP = O ^ fl;
                if (cP == 0ULL) {
                    best = 64;
                    best_sq = static_cast<uint8_t>(sq);
                    out_best_move = static_cast<int>(best_sq);
                    if (64 >= beta) {
                        store_here(64, 64, best_sq);
                        return 64;
                    }
                    continue;
                }
                uint64_t cO = P ^ fl ^ (1ULL << sq);
                uint64_t c_key = 0ULL;
                if (empties >= 12) {
                    c_key = hash_board(cP, cO);
                    prefetch_child(c_key);
                }
                list[n++] = EndgameMoveEntry{cP, cO, c_key, 0, 0, static_cast<uint8_t>(sq)};
            }

            if (empties >= 12) {
                for (int i = 0; i < n; ++i) {
                    int c_lo = -65, c_hi = 65;
                    bool c_exact = false;
                    if (local_tt != nullptr && child_emp <= 13) {
                        uint8_t dummy_m = MOVE_NONE;
                        c_exact = local_tt->probe(list[i].key, child_emp, c_lo, c_hi, dummy_m);
                    } else {
                        TTData c_td{};
                        if (tt.probe(list[i].key, c_td) &&
                            c_td.is_exact && c_td.mpc_level == 0 &&
                            c_td.depth >= child_emp) {
                            c_exact = true;
                            c_lo = (c_td.score_lo >= -64) ? static_cast<int>(c_td.score_lo) : -65;
                            c_hi = (c_td.score_hi <= 64)  ? static_cast<int>(c_td.score_hi) : 65;
                        }
                    }
                    if (c_exact) {
                        if (c_hi <= 64) {
                            int lb = -c_hi;
                            if (lb >= beta) {
                                out_best_move = static_cast<int>(list[i].sq);
                                store_here(lb, 65, list[i].sq);
                                return lb;
                            }
                            list[i].etc_bonus = (64 - c_hi) * 6;
                        }
                        if (c_lo >= -64) {
                            int ub = -c_lo;
                            if (ub <= alpha) {
                                if (ub > best) {
                                    best = ub;
                                    best_sq = list[i].sq;
                                }
                                list[i] = list[--n];
                                --i;
                                continue;
                            }
                        }
                    }
                }
            }

            score_endgame_moves_abort(list, n, P, O, parity, empties, nodes, tid, mo_eval);

            for (int i = 0; i < n; ++i) {
                int best_idx = i;
                for (int j = i + 1; j < n; ++j) {
                    if (list[j].key_score < list[best_idx].key_score) {
                        best_idx = j;
                    }
                }
                if (best_idx != i) {
                    std::swap(list[i], list[best_idx]);
                }
                if (try_child(list[i].sq, list[i].cP, list[i].cO)) {
                    if (aborted) return SCORE_ABORT;
                    break;
                }
            }
        }
    }

    if (aborted) return SCORE_ABORT;

    out_best_move = static_cast<int>(best_sq);
    store_here((best > a0) ? best : -65, (best < b0) ? best : 65, best_sq);
    return best;
}

} // namespace detail

// Root NWS (Null-Window Search) endgame driver returning exact disc diff [-64, +64].
inline int solve_endgame_nws(uint64_t P, uint64_t O, TranspositionTable& tt, uint8_t gen,
                             int& best_move, uint64_t& nodes, int initial_guess = 0,
                             const eval::EndgameMoEval* mo_eval = nullptr,
                             bool use_local_tt = false) {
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
        return -solve_endgame_nws(O, P, tt, gen, dummy_move, nodes, -initial_guess, mo_eval, use_local_tt);
    }

    const uint8_t parity = compute_parity(P, O);
    std::unique_ptr<LocalEndgameTT> local_tt;
    AbortGuard no_abort{nullptr, false, {}, false};
    if (use_local_tt) {
        local_tt = std::make_unique<LocalEndgameTT>();
    }

    int lo = -64;
    int hi = 64;
    best_move = MOVE_NONE;

    int test = (initial_guess + 1) & ~1;
    if (test <= lo) test = lo + 2;
    if (test > hi)  test = hi;

    while (lo < hi) {
        int step_move = MOVE_NONE;
        int sc = (mo_eval != nullptr || use_local_tt)
            ? detail::solve_endgame_root_window_abort(
                  P, O, test - 1, test, parity, empties, tt, gen, step_move, nodes,
                  no_abort, 0, local_tt.get(), mo_eval)
            : detail::solve_endgame_root_window(
                  P, O, test - 1, test, parity, empties, tt, gen, step_move, nodes);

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
        best_move = bb::ctz(moves);
    }
    return lo;
}

// Multi-threaded Lazy SMP NWS endgame solver (falls back to single-thread for <= 1).
inline int solve_endgame_nws_smp(uint64_t P, uint64_t O, TranspositionTable& tt, uint8_t gen,
                                 int num_threads, int& best_move, uint64_t& total_nodes,
                                 int initial_guess = 0,
                                 const eval::EndgameMoEval* mo_eval = nullptr,
                                 bool use_local_tt = false) {
    if (num_threads <= 1) {
        return solve_endgame_nws(P, O, tt, gen, best_move, total_nodes, initial_guess, mo_eval, use_local_tt);
    }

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
        return -solve_endgame_nws_smp(O, P, tt, gen, num_threads, dummy_move, total_nodes,
                                      -initial_guess, mo_eval, use_local_tt);
    }

    std::atomic<bool> stop{false};
    const uint8_t parity = compute_parity(P, O);
    std::vector<uint64_t> helper_nodes(static_cast<size_t>(num_threads - 1), 0ULL);
    std::vector<std::thread> helpers;
    helpers.reserve(static_cast<size_t>(num_threads - 1));

    for (int tid = 1; tid < num_threads; ++tid) {
        helpers.emplace_back([&, tid]() {
            AbortGuard h_abort{&stop, false, {}, false};
            std::unique_ptr<LocalEndgameTT> h_ltt;
            if (use_local_tt) h_ltt = std::make_unique<LocalEndgameTT>();
            uint64_t h_nodes = 0;
            int offset = (tid == 1) ? 2 : ((tid == 2) ? -2 : 4);
            int test = ((initial_guess + offset + 1) & ~1);
            test = std::clamp(test, -62, 64);
            int h_lo = -64;
            int h_hi = 64;
            while (!stop.load(std::memory_order_relaxed) && h_lo < h_hi) {
                int dummy = MOVE_NONE;
                int sc = detail::solve_endgame_root_window_abort(
                    P, O, test - 1, test, parity, empties, tt, gen, dummy, h_nodes, h_abort,
                    tid, h_ltt.get(), mo_eval
                );
                if (std::abs(sc) >= SCORE_ABORT || stop.load(std::memory_order_relaxed)) break;
                if (sc >= test) {
                    int even_sc = (sc & 1) ? (sc + 1) : sc;
                    h_lo = std::min(h_hi, std::max(h_lo, std::max(test, even_sc)));
                } else {
                    int even_sc = (sc & 1) ? (sc - 1) : sc;
                    h_hi = std::max(h_lo, std::min(h_hi, std::min(test - 2, even_sc)));
                }
                if (h_lo < h_hi) {
                    int half = (h_hi - h_lo) / 2;
                    test = h_lo + ((half + 1) & ~1);
                    if (test <= h_lo) test = h_lo + 2;
                }
            }
            helper_nodes[static_cast<size_t>(tid - 1)] = h_nodes;
        });
    }

    std::unique_ptr<LocalEndgameTT> m_ltt;
    if (use_local_tt) m_ltt = std::make_unique<LocalEndgameTT>();
    AbortGuard m_abort{&stop, false, {}, true};
    int lo = -64;
    int hi = 64;
    best_move = MOVE_NONE;
    int test = (initial_guess + 1) & ~1;
    if (test <= lo) test = lo + 2;
    if (test > hi)  test = hi;

    while (lo < hi) {
        int step_move = MOVE_NONE;
        int sc = detail::solve_endgame_root_window_abort(
            P, O, test - 1, test, parity, empties, tt, gen, step_move, total_nodes, m_abort,
            0, m_ltt.get(), mo_eval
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

    stop.store(true, std::memory_order_relaxed);
    for (auto& th : helpers) th.join();
    for (uint64_t hn : helper_nodes) total_nodes += hn;

    if (best_move == MOVE_NONE) {
        best_move = bb::ctz(moves);
    }
    return lo;
}

} // namespace p2c::search
