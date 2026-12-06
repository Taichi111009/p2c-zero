#pragma once

#include <array>
#include <cstdint>

#include "core/bitboard_simd.hpp"

namespace p2c::search {

// Verified via FFO #40-47 Neoverse N1 A/B tuning
inline constexpr bool kUseEdgeStabilityLut = false;

// Minimum |alpha| / |-beta| threshold by empty count before invoking stability_cutoff.
// Avoids wasting stability computation on emp 4..9 when target bound is unreachable.
inline constexpr std::array<int8_t, 65> STABILITY_THRESHOLD = {{
    99, 99, 99, 99,  // 0..3 (handled by last1..3)
     6,  6,  8, 10, 12, 14, // 4..9
    -64,-64,-64,-64,-64,-64,-64,-64,-64,-64, // 10..19
    -64,-64,-64,-64,-64,-64,-64,-64,-64,-64, // 20..29
    -64,-64,-64,-64,-64,-64,-64,-64,-64,-64, // 30..39
    -64,-64,-64,-64,-64,-64,-64,-64,-64,-64, // 40..49
    -64,-64,-64,-64,-64,-64,-64,-64,-64,-64, // 50..59
    -64,-64,-64,-64,-64                     // 60..64
}};

struct EdgeStabilityLut {
    // Indexed by (static_cast<uint32_t>(p_byte) << 8) | o_byte -> 64 KiB
    std::array<uint8_t, 65536> table{};
    std::array<uint64_t, 256> col0_scatter{};

    EdgeStabilityLut() noexcept {
        for (int i = 0; i < 256; ++i) {
            uint64_t c0 = 0ULL;
            for (int r = 0; r < 8; ++r) {
                if ((i >> r) & 1) c0 |= (1ULL << (r * 8));
            }
            col0_scatter[static_cast<size_t>(i)] = c0;
        }

        // Compute sound 1D edge-stability by exhaustive closure over empty squares:
        // Any empty bit e can be filled by either C or Opp (with edge bracket flips OR
        // vertical/diagonal placement onto e). Bits of C that remain occupied by C in ALL
        // reachable closures are guaranteed immune to flips along that edge.
        // Note: 3^8 = 6,561 valid non-overlapping (p, o) pairs; cache base^3 index in [0..6561).
        std::array<int16_t, 6561> memo;
        memo.fill(-1);

        auto encode3 = [](uint8_t p, uint8_t o) constexpr noexcept -> int {
            int code = 0;
            int mul = 1;
            for (int i = 0; i < 8; ++i) {
                const int tr = ((p >> i) & 1) ? 1 : (((o >> i) & 1) ? 2 : 0);
                code += tr * mul;
                mul *= 3;
            }
            return code;
        };

        auto flip_line = [](uint8_t mover, uint8_t opp, int sq) noexcept -> uint8_t {
            uint8_t fl = 0;
            // Left
            uint8_t l = 0;
            for (int j = sq - 1; j >= 0; --j) {
                const uint8_t b = static_cast<uint8_t>(1u << j);
                if (opp & b) l |= b;
                else { if (mover & b) fl |= l; break; }
            }
            // Right
            uint8_t r = 0;
            for (int j = sq + 1; j < 8; ++j) {
                const uint8_t b = static_cast<uint8_t>(1u << j);
                if (opp & b) r |= b;
                else { if (mover & b) fl |= r; break; }
            }
            return fl;
        };

        auto solve_stable = [&](auto& self, uint8_t p, uint8_t o) -> uint8_t {
            const int key = encode3(p, o);
            if (memo[static_cast<size_t>(key)] >= 0) {
                return static_cast<uint8_t>(memo[static_cast<size_t>(key)]);
            }
            uint8_t res = p;
            const uint8_t empty = static_cast<uint8_t>(~(p | o));
            if (empty == 0u) {
                memo[static_cast<size_t>(key)] = static_cast<int16_t>(res);
                return res;
            }
            uint8_t em = empty;
            while (em && res) {
                const int sq = bb::ctz(em);
                em &= static_cast<uint8_t>(em - 1u);
                const uint8_t bit = static_cast<uint8_t>(1u << sq);
                // Case 1: O plays on empty sq (flips P along edge)
                {
                    const uint8_t fl = flip_line(o, p, sq);
                    const uint8_t np = static_cast<uint8_t>(p & ~fl);
                    const uint8_t no = static_cast<uint8_t>(o | fl | bit);
                    res &= self(self, np, no);
                }
                // Case 2: P plays on empty sq (P claims bit and flips O along edge)
                if (res) {
                    const uint8_t fl = flip_line(p, o, sq);
                    const uint8_t np = static_cast<uint8_t>(p | fl | bit);
                    const uint8_t no = static_cast<uint8_t>(o & ~fl);
                    res &= self(self, np, no);
                }
            }
            memo[static_cast<size_t>(key)] = static_cast<int16_t>(res);
            return res;
        };

        for (uint32_t p = 0; p < 256u; ++p) {
            for (uint32_t o = 0; o < 256u; ++o) {
                if ((p & o) != 0u) continue;
                table[(p << 8) | o] = solve_stable(solve_stable, static_cast<uint8_t>(p), static_cast<uint8_t>(o));
            }
        }
    }
};

inline const EdgeStabilityLut& edge_stability_lut() noexcept {
    static const EdgeStabilityLut lut;
    return lut;
}

// Extract 8-bit col-0 pattern (rows 0..7 at col 0 -> bits 0..7) and col-7 pattern (shift bb >> 7).
inline uint8_t pack_col0_byte(uint64_t x) noexcept {
    const uint64_t c0 = x & 0x0101010101010101ULL;
    return static_cast<uint8_t>((c0 * 0x0102040810204080ULL) >> 56);
}

inline uint64_t edge_stable_discs(uint64_t C, uint64_t Opp) noexcept {
    const auto& lut = edge_stability_lut();
    const uint32_t r0_p = static_cast<uint32_t>(C & 0xFFu);
    const uint32_t r0_o = static_cast<uint32_t>(Opp & 0xFFu);
    const uint32_t r7_p = static_cast<uint32_t>(C >> 56);
    const uint32_t r7_o = static_cast<uint32_t>(Opp >> 56);
    const uint32_t c0_p = pack_col0_byte(C);
    const uint32_t c0_o = pack_col0_byte(Opp);
    const uint32_t c7_p = pack_col0_byte(C >> 7);
    const uint32_t c7_o = pack_col0_byte(Opp >> 7);

    uint64_t s = static_cast<uint64_t>(lut.table[(r0_p << 8) | r0_o]);
    s |= (static_cast<uint64_t>(lut.table[(r7_p << 8) | r7_o]) << 56);
    s |= lut.col0_scatter[lut.table[(c0_p << 8) | c0_o]];
    s |= (lut.col0_scatter[lut.table[(c7_p << 8) | c7_o]] << 7);
    return s;
}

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
inline uint64_t get_stable_discs(uint64_t C, const FullLines& fl, uint64_t Opp = 0ULL) noexcept {
    constexpr uint64_t kCorners  = 0x8100000000000081ULL;
    constexpr uint64_t kEdgeH    = 0x8181818181818181ULL;
    constexpr uint64_t kEdgeV    = 0xFF000000000000FFULL;
    constexpr uint64_t kEdgeAll  = 0xFF818181818181FFULL;

    uint64_t S = (C & kCorners) |
                 (C & fl.h & fl.v & fl.d7 & fl.d9);
    if constexpr (kUseEdgeStabilityLut) {
        if ((C & kEdgeAll) != 0ULL) {
            S |= edge_stable_discs(C, Opp);
        }
    } else {
        S |= (C & fl.h & kEdgeV) | (C & fl.v & kEdgeH);
    }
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
    return get_stable_discs(C, compute_full_lines(occ), occ & ~C);
}

// Sound alpha-beta stability cutoff for endgame search (empties-gated threshold overload).
// Returns true and sets out_score when stable discs prove score <= alpha or score >= beta.
inline bool stability_cutoff(uint64_t P, uint64_t O, int alpha, int beta,
                             int empties, int& out_score) noexcept {
    const int thr = (empties >= 0 && empties <= 64) ? STABILITY_THRESHOLD[empties] : -64;
    if (alpha < thr && -beta < thr) {
        return false;
    }
    const int cnt_O = bb::popcount(O);
    const bool can_cut_alpha = (alpha >= thr) && (64 - 2 * cnt_O <= alpha);
    const int cnt_P = bb::popcount(P);
    const bool can_cut_beta  = (-beta >= thr) && (2 * cnt_P - 64 >= beta);
    if (!can_cut_alpha && !can_cut_beta) {
        return false;
    }

    constexpr uint64_t kCorners = 0x8100000000000081ULL;
    const uint64_t occ = P | O;
    if (empties <= 9 && (occ & kCorners) == 0ULL) {
        return false;
    }
    const FullLines fl = compute_full_lines(occ);
    if ((occ & kCorners) == 0ULL && (fl.h & fl.v & fl.d7 & fl.d9) == 0ULL) {
        return false;
    }

    if (can_cut_alpha && ((O & kCorners) != 0ULL || empties >= 10)) {
        uint64_t sO = get_stable_discs(O, fl, P);
        int upper = 64 - 2 * bb::popcount(sO);
        if (upper <= alpha) {
            out_score = upper;
            return true;
        }
    }
    if (can_cut_beta && ((P & kCorners) != 0ULL || empties >= 10)) {
        uint64_t sP = get_stable_discs(P, fl, O);
        int lower = 2 * bb::popcount(sP) - 64;
        if (lower >= beta) {
            out_score = lower;
            return true;
        }
    }
    return false;
}

inline bool stability_cutoff(uint64_t P, uint64_t O, int alpha, int beta, int& out_score) noexcept {
    return stability_cutoff(P, O, alpha, beta, 64 - bb::popcount(P | O), out_score);
}

} // namespace p2c::search
