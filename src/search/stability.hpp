#pragma once

#include <cstdint>

#include "core/bitboard_simd.hpp"

namespace p2c::search {

struct FullLines {
    uint64_t h;
    uint64_t v;
    uint64_t d7;
    uint64_t d9;
};

// Tableless bit-parallel full-line detection on occupied bitboard occ = P | O.
inline FullLines compute_full_lines(uint64_t occ) noexcept {
    // Horizontal (bytes == 0xFF)
    uint64_t ht = ((occ & 0x7F7F7F7F7F7F7F7FULL) + 0x0101010101010101ULL) &
                  occ & 0x8080808080808080ULL;
    uint64_t full_h = (ht >> 7) * 0xFFULL;

    // Vertical (columns == 0x0101010101010101)
    uint64_t vt = occ & (occ >> 8);
    vt &= (vt >> 16);
    vt &= (vt >> 32);
    uint64_t full_v = (vt & 0xFFULL) * 0x0101010101010101ULL;

    // Diagonal +7 and +9 via empty-square propagation
    const uint64_t empty = ~occ;

    uint64_t ep7 = empty;
    ep7 |= (ep7 >> 7)  & 0xFEFEFEFEFEFEFEFEULL;
    ep7 |= (ep7 >> 14) & 0xFCFCFCFCFCFCFCFCULL;
    ep7 |= (ep7 >> 28) & 0xF0F0F0F0F0F0F0F0ULL;
    uint64_t em7 = empty;
    em7 |= (em7 << 7)  & 0x7F7F7F7F7F7F7F7FULL;
    em7 |= (em7 << 14) & 0x3F3F3F3F3F3F3F3FULL;
    em7 |= (em7 << 28) & 0x0F0F0F0F0F0F0F0FULL;
    uint64_t full_d7 = ~(ep7 | em7);

    uint64_t ep9 = empty;
    ep9 |= (ep9 >> 9)  & 0x7F7F7F7F7F7F7F7FULL;
    ep9 |= (ep9 >> 18) & 0x3F3F3F3F3F3F3F3FULL;
    ep9 |= (ep9 >> 36) & 0x0F0F0F0F0F0F0F0FULL;
    uint64_t em9 = empty;
    em9 |= (em9 << 9)  & 0xFEFEFEFEFEFEFEFEULL;
    em9 |= (em9 << 18) & 0xFCFCFCFCFCFCFCFCULL;
    em9 |= (em9 << 36) & 0xF0F0F0F0F0F0F0F0ULL;
    uint64_t full_d9 = ~(ep9 | em9);

    return FullLines{full_h, full_v, full_d7, full_d9};
}

// Sound subset of truly stable discs of color C (zero overestimation guaranteed).
inline uint64_t get_stable_discs(uint64_t C, const FullLines& fl) noexcept {
    constexpr uint64_t kCorners  = 0x8100000000000081ULL;
    constexpr uint64_t kEdgeH    = 0x8181818181818181ULL;
    constexpr uint64_t kEdgeV    = 0xFF000000000000FFULL;
    constexpr uint64_t kEdgeAll  = 0xFF818181818181FFULL;

    uint64_t S = (C & kCorners) |
                 (C & fl.h & fl.v & fl.d7 & fl.d9) |
                 (C & fl.h & kEdgeV) |
                 (C & fl.v & kEdgeH);
    if (S == 0ULL) {
        return 0ULL;
    }

    const uint64_t base_h  = fl.h  | kEdgeH;
    const uint64_t base_v  = fl.v  | kEdgeV;
    const uint64_t base_d7 = fl.d7 | kEdgeAll;
    const uint64_t base_d9 = fl.d9 | kEdgeAll;

    while (true) {
        uint64_t safe_h  = base_h  | ((S & 0x7F7F7F7F7F7F7F7FULL) << 1) | ((S & 0xFEFEFEFEFEFEFEFEULL) >> 1);
        uint64_t safe_v  = base_v  | (S << 8) | (S >> 8);
        uint64_t safe_d7 = base_d7 | ((S & 0xFEFEFEFEFEFEFEFEULL) << 7) | ((S & 0x7F7F7F7F7F7F7F7FULL) >> 7);
        uint64_t safe_d9 = base_d9 | ((S & 0x7F7F7F7F7F7F7F7FULL) << 9) | ((S & 0xFEFEFEFEFEFEFEFEULL) >> 9);

        uint64_t S_next = S | (C & safe_h & safe_v & safe_d7 & safe_d9);
        if (S_next == S) {
            break;
        }
        S = S_next;
    }
    return S;
}

inline uint64_t get_stable_discs(uint64_t C, uint64_t occ) noexcept {
    return get_stable_discs(C, compute_full_lines(occ));
}

// Sound alpha-beta stability cutoff for endgame search.
// Returns true and sets out_score when stable discs prove score <= alpha or score >= beta.
inline bool stability_cutoff(uint64_t P, uint64_t O, int alpha, int beta, int& out_score) noexcept {
    const int cnt_O = bb::popcount(O);
    const bool can_cut_alpha = (64 - 2 * cnt_O <= alpha);
    const int cnt_P = bb::popcount(P);
    const bool can_cut_beta  = (2 * cnt_P - 64 >= beta);
    if (!can_cut_alpha && !can_cut_beta) {
        return false;
    }

    constexpr uint64_t kCorners = 0x8100000000000081ULL;
    const uint64_t occ = P | O;
    const FullLines fl = compute_full_lines(occ);
    if ((occ & kCorners) == 0ULL && (fl.h & fl.v & fl.d7 & fl.d9) == 0ULL) {
        return false;
    }

    if (can_cut_alpha) {
        uint64_t sO = get_stable_discs(O, fl);
        int upper = 64 - 2 * bb::popcount(sO);
        if (upper <= alpha) {
            out_score = upper;
            return true;
        }
    }
    if (can_cut_beta) {
        uint64_t sP = get_stable_discs(P, fl);
        int lower = 2 * bb::popcount(sP) - 64;
        if (lower >= beta) {
            out_score = lower;
            return true;
        }
    }
    return false;
}

} // namespace p2c::search
