#pragma once

#include <array>
#include <cstdint>

#include "core/bitboard_simd.hpp"

namespace p2c::search {

// Verified via FFO #40-47 Neoverse N1 A/B tuning
#ifndef P2C_USE_EDGE_STAB_LUT
#define P2C_USE_EDGE_STAB_LUT 0
#endif
#ifndef P2C_STAB_NWS_ONE_SIDED
#define P2C_STAB_NWS_ONE_SIDED 0
#endif
inline constexpr bool kUseEdgeStabilityLut = (P2C_USE_EDGE_STAB_LUT != 0);
inline constexpr bool kUseEdgeStabilityLut10Plus = false;

// Minimum |alpha| / |-beta| threshold by empty count before invoking stability_cutoff.
// Avoids wasting stability computation on emp 4..9 when target bound is unreachable.
inline constexpr std::array<int8_t, 65> STABILITY_THRESHOLD = {{
    99, 99, 99, 99, 6, 8, 10, 12,
    14, 16, 18, 20, 22, 26, 28, 30,
    32, 34, 36, 38, 40, 42, 44, 46,
    48, 48, 50, 50, 52, 52, 54, 54,
    56, 56, 58, 58, 60, 60, 62, 62,
    64, 64, 64, 64, 64, 64, 64, 64,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99
}};

// Fast pure-bitboard 4-corner + adjacent-edge stability count (Edax 4-op branchless formula).
inline int get_corner_stability(uint64_t C) noexcept {
    const uint64_t stable = ((((0x0100000000000001ULL & C) << 1) |
                              ((0x8000000000000080ULL & C) >> 1) |
                              ((0x0000000000000081ULL & C) << 8) |
                              ((0x8100000000000000ULL & C) >> 8) |
                              0x8100000000000081ULL) & C);
    return bb::popcount(stable);
}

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

    uint64_t s = 0ULL;
    if (r0_p != 0u && ((r0_p | r0_o) != 0xFFu)) {
        s |= static_cast<uint64_t>(lut.table[(r0_p << 8) | r0_o]);
    }
    if (r7_p != 0u && ((r7_p | r7_o) != 0xFFu)) {
        s |= (static_cast<uint64_t>(lut.table[(r7_p << 8) | r7_o]) << 56);
    }
    if (c0_p != 0u && ((c0_p | c0_o) != 0xFFu)) {
        s |= lut.col0_scatter[lut.table[(c0_p << 8) | c0_o]];
    }
    if (c7_p != 0u && ((c7_p | c7_o) != 0xFFu)) {
        s |= (lut.col0_scatter[lut.table[(c7_p << 8) | c7_o]] << 7);
    }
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
    uint64_t h = occ, v = occ, l7 = occ, l9 = occ, r7 = occ, r9 = occ;

    h &= h >> 1;
    h &= h >> 2;
    h &= h >> 4;
    const uint64_t full_h = (h & 0x0101010101010101ULL) * 0xFFULL;

    v &= (v >> 8)  | (v << 56);
    v &= (v >> 16) | (v << 48);
    v &= (v >> 32) | (v << 32);
    const uint64_t full_v = v;

    l7 &= 0xFF01010101010101ULL | (l7 >> 7);  r7 &= 0x80808080808080FFULL | (r7 << 7);
    l7 &= 0xFFFF030303030303ULL | (l7 >> 14); r7 &= 0xC0C0C0C0C0C0FFFFULL | (r7 << 14);
    l7 &= 0xFFFFFFFF0F0F0F0FULL | (l7 >> 28); r7 &= 0xF0F0F0F0FFFFFFFFULL | (r7 << 28);
    const uint64_t full_d7 = l7 & r7;

    l9 &= 0xFF80808080808080ULL | (l9 >> 9);  r9 &= 0x01010101010101FFULL | (r9 << 9);
    l9 &= 0xFFFFC0C0C0C0C0C0ULL | (l9 >> 18); r9 &= 0x030303030303FFFFULL | (r9 << 18);
    const uint64_t full_d9 = l9 & r9 & (0x0F0F0F0FF0F0F0F0ULL | (l9 >> 36) | (r9 << 36));

    return FullLines{full_h, full_v, full_d7, full_d9};
}

// Zero-LUT 3-stage parallel-prefix edge-run pre-seed:
// Seeds contiguous same-color runs anchored at all 4 corners plus full edges (0B memory traffic).
inline uint64_t seed_edge_runs_zero_lut(uint64_t C, uint64_t full_h, uint64_t full_v) noexcept {
    constexpr uint64_t kEdgeH = 0x8181818181818181ULL;
    constexpr uint64_t kEdgeV = 0xFF000000000000FFULL;

    const uint64_t ch = C & kEdgeV;
    uint64_t hl = ch & 0x0100000000000001ULL;
    hl |= ch & (hl << 1);
    const uint64_t c2l = ch & (ch << 1);
    hl |= c2l & (hl << 2);
    const uint64_t c4l = c2l & (c2l << 2);
    hl |= c4l & (hl << 4);

    uint64_t hr = ch & 0x8000000000000080ULL;
    hr |= ch & (hr >> 1);
    const uint64_t c2r = ch & (ch >> 1);
    hr |= c2r & (hr >> 2);
    const uint64_t c4r = c2r & (c2r >> 2);
    hr |= c4r & (hr >> 4);

    const uint64_t cv = C & kEdgeH;
    uint64_t vu = cv & 0x0000000000000081ULL;
    vu |= cv & (vu << 8);
    const uint64_t u2 = cv & (cv << 8);
    vu |= u2 & (vu << 16);
    const uint64_t u4 = u2 & (u2 << 16);
    vu |= u4 & (vu << 32);

    uint64_t vd = cv & 0x8100000000000000ULL;
    vd |= cv & (vd >> 8);
    const uint64_t d2 = cv & (cv >> 8);
    vd |= d2 & (vd >> 16);
    const uint64_t d4 = d2 & (d2 >> 16);
    vd |= d4 & (vd >> 32);

    return hl | hr | vu | vd | (ch & full_h) | (cv & full_v);
}

// Sound subset of truly stable discs of color C given pre-seeded edge runs (zero overestimation guaranteed).
inline uint64_t get_stable_discs_seeded(uint64_t C, const FullLines& fl,
                                        uint64_t edge_seed, uint64_t Opp = 0ULL,
                                        bool use_edge_lut = false) noexcept {
    constexpr uint64_t kEdgeH    = 0x8181818181818181ULL;
    constexpr uint64_t kEdgeV    = 0xFF000000000000FFULL;
    constexpr uint64_t kEdgeAll  = 0xFF818181818181FFULL;
    constexpr uint64_t kIntMask  = 0x007E7E7E7E7E7E00ULL;

    uint64_t S = edge_seed
               | (C & kEdgeV & fl.h)
               | (C & kEdgeH & fl.v)
               | (C & fl.h & fl.v & fl.d7 & fl.d9);
    if ((kUseEdgeStabilityLut || use_edge_lut) && (C & kEdgeAll) != 0ULL) {
        S |= edge_stable_discs(C, Opp);
    }
    if (S == 0ULL) {
        return 0ULL;
    }

    const uint64_t C_int = C & kIntMask;
    if ((C_int & ~S) == 0ULL) {
        return S;
    }

    const uint64_t base_h  = fl.h  | kEdgeH;
    const uint64_t base_v  = fl.v  | kEdgeV;
    const uint64_t base_d7 = fl.d7 | kEdgeAll;
    const uint64_t base_d9 = fl.d9 | kEdgeAll;

    // base_h / base_d7 / base_d9 already have A-file & H-file bits set to 1,
    // so horizontal/diagonal wrap bits are absorbed without 6 redundant column masks.
    while (true) {
        uint64_t safe_h  = base_h  | (S << 1) | (S >> 1);
        uint64_t safe_v  = base_v  | (S << 8) | (S >> 8);
        uint64_t safe_d7 = base_d7 | (S << 7) | (S >> 7);
        uint64_t safe_d9 = base_d9 | (S << 9) | (S >> 9);

        uint64_t S_next = S | (C_int & safe_h & safe_v & safe_d7 & safe_d9);
        if (S_next == S) {
            break;
        }
        S = S_next;
    }
    return S;
}

// Sound subset of truly stable discs of color C (zero overestimation guaranteed).
inline uint64_t get_stable_discs(uint64_t C, const FullLines& fl, uint64_t Opp = 0ULL) noexcept {
    return get_stable_discs_seeded(C, fl, seed_edge_runs_zero_lut(C, 0ULL, 0ULL), Opp);
}

inline uint64_t get_stable_discs(uint64_t C, uint64_t occ) noexcept {
    return get_stable_discs(C, compute_full_lines(occ), occ & ~C);
}

// Sound alpha-beta stability cutoff for endgame search (empties-gated threshold overload).
// Returns true and sets out_score when stable discs prove score <= alpha or score >= beta.
inline bool stability_cutoff(uint64_t P, uint64_t O, int alpha, int beta,
                             int empties, int& out_score) noexcept {
    const int thr = (empties >= 0 && empties <= 64) ? STABILITY_THRESHOLD[empties] : 99;
    if (alpha < thr && -beta < thr) {
        return false;
    }
    constexpr uint64_t kCorners = 0x8100000000000081ULL;
    const uint64_t occ = P | O;
    if ((occ & kCorners) == 0ULL) {
        return false;
    }
    const int cnt_O = bb::popcount(O);
    const int cnt_P = 64 - empties - cnt_O;
    const bool can_cut_alpha = (alpha >= thr) && ((O & kCorners) != 0ULL) && (64 - 2 * cnt_O <= alpha);
    const bool can_cut_beta  = (-beta >= thr) && ((P & kCorners) != 0ULL) && (2 * cnt_P - 64 >= beta);
    if (!can_cut_alpha && !can_cut_beta) {
        return false;
    }

    uint64_t sO_edge = 0ULL;
    if (can_cut_alpha) {
        sO_edge = seed_edge_runs_zero_lut(O, 0ULL, 0ULL);
        const int upper_edge = 64 - 2 * bb::popcount(sO_edge);
        if (upper_edge <= alpha) {
            out_score = upper_edge;
            return true;
        }
    }
    uint64_t sP_edge = 0ULL;
    if (can_cut_beta) {
        sP_edge = seed_edge_runs_zero_lut(P, 0ULL, 0ULL);
        const int lower_edge = 2 * bb::popcount(sP_edge) - 64;
        if (lower_edge >= beta) {
            out_score = lower_edge;
            return true;
        }
    }

    const FullLines fl = compute_full_lines(occ);
    const bool use_elut = (kUseEdgeStabilityLut10Plus && empties >= 10);
    if (can_cut_alpha) {
        const uint64_t sO = get_stable_discs_seeded(O, fl, sO_edge, P, use_elut);
        if (sO != sO_edge) {
            const int upper = 64 - 2 * bb::popcount(sO);
            if (upper <= alpha) {
                out_score = upper;
                return true;
            }
        }
    }
    if (can_cut_beta) {
        const uint64_t sP = get_stable_discs_seeded(P, fl, sP_edge, O, use_elut);
        if (sP != sP_edge) {
            const int lower = 2 * bb::popcount(sP) - 64;
            if (lower >= beta) {
                out_score = lower;
                return true;
            }
        }
    }
    return false;
}

// Out-of-line slow path for stability_cutoff_nws (only entered when threshold & corner guards pass).
__attribute__((noinline))
inline bool stability_cutoff_nws_slow(uint64_t P, uint64_t O, int alpha,
                                      int empties, int& out_score) noexcept {
#if P2C_STAB_NWS_ONE_SIDED
    const int cnt_O = bb::popcount(O);
    if (64 - 2 * cnt_O > alpha) {
        return false;
    }
    const uint64_t sO_edge = seed_edge_runs_zero_lut(O, 0ULL, 0ULL);
    const int upper_edge = 64 - 2 * bb::popcount(sO_edge);
    if (upper_edge <= alpha) {
        out_score = upper_edge;
        return true;
    }
    const bool use_elut = (kUseEdgeStabilityLut10Plus && empties >= 10);
    const uint64_t sO = get_stable_discs_seeded(O, compute_full_lines(P | O), sO_edge, P, use_elut);
    if (sO == sO_edge) return false;
    const int upper = 64 - 2 * bb::popcount(sO);
    if (upper <= alpha) {
        out_score = upper;
        return true;
    }
#else
    constexpr uint64_t kCorners = 0x8100000000000081ULL;
    if (alpha >= 0) {
        if ((O & kCorners) == 0ULL) {
            return false;
        }
        const int cnt_O = bb::popcount(O);
        if (64 - 2 * cnt_O > alpha) {
            return false;
        }
        const uint64_t sO_edge = seed_edge_runs_zero_lut(O, 0ULL, 0ULL);
        const int upper_edge = 64 - 2 * bb::popcount(sO_edge);
        if (upper_edge <= alpha) {
            out_score = upper_edge;
            return true;
        }
        const bool use_elut = (kUseEdgeStabilityLut10Plus && empties >= 10);
        const uint64_t sO = get_stable_discs_seeded(O, compute_full_lines(P | O), sO_edge, P, use_elut);
        if (sO == sO_edge) return false;
        const int upper = 64 - 2 * bb::popcount(sO);
        if (upper <= alpha) {
            out_score = upper;
            return true;
        }
    } else {
        if ((P & kCorners) == 0ULL) {
            return false;
        }
        const int cnt_P = bb::popcount(P);
        if (2 * cnt_P - 64 <= alpha) {
            return false;
        }
        const uint64_t sP_edge = seed_edge_runs_zero_lut(P, 0ULL, 0ULL);
        const int lower_edge = 2 * bb::popcount(sP_edge) - 64;
        if (lower_edge > alpha) {
            out_score = lower_edge;
            return true;
        }
        const bool use_elut = (kUseEdgeStabilityLut10Plus && empties >= 10);
        const uint64_t sP = get_stable_discs_seeded(P, compute_full_lines(P | O), sP_edge, O, use_elut);
        if (sP == sP_edge) return false;
        const int lower = 2 * bb::popcount(sP) - 64;
        if (lower > alpha) {
            out_score = lower;
            return true;
        }
    }
#endif
    return false;
}

// Fast inline entry for Null-Window Search (beta == alpha + 1):
// Rejects threshold-unreachable and cornerless nodes inline with zero call overhead.
__attribute__((always_inline))
inline bool stability_cutoff_nws(uint64_t P, uint64_t O, int alpha,
                                 int empties, int& out_score) noexcept {
    const int thr = (empties >= 0 && empties <= 64) ? STABILITY_THRESHOLD[empties] : 99;
#if P2C_STAB_NWS_ONE_SIDED
    if (__builtin_expect(alpha < thr, 1)) return false;
    if (__builtin_expect((O & 0x8100000000000081ULL) == 0ULL, 1)) return false;
#else
    if (__builtin_expect(alpha < thr && alpha >= -thr, 1)) return false;
    if (__builtin_expect(((P | O) & 0x8100000000000081ULL) == 0ULL, 1)) return false;
#endif
    return stability_cutoff_nws_slow(P, O, alpha, empties, out_score);
}

// Phase E45: Dedicated one-sided (fail-low) stability cutoff for endgame NWS search.
// Leaves two-sided stability_cutoff_nws() intact for test_layer1 and general callers.
inline constexpr int kNoStabCutoff = 127;

__attribute__((noinline))
inline int stability_cutoff_nws_1sided_val_slow(uint64_t P, uint64_t O, int alpha,
                                                int empties) noexcept {
    const int cnt_O = bb::popcount(O);
    if (64 - 2 * cnt_O > alpha) {
        return kNoStabCutoff;
    }
    const uint64_t sO_edge = seed_edge_runs_zero_lut(O, 0ULL, 0ULL);
    const int upper_edge = 64 - 2 * bb::popcount(sO_edge);
    if (upper_edge <= alpha) {
        return upper_edge;
    }
    const bool use_elut = (kUseEdgeStabilityLut10Plus && empties >= 10);
    const uint64_t sO = get_stable_discs_seeded(O, compute_full_lines(P | O), sO_edge, P, use_elut);
    if (sO == sO_edge) return kNoStabCutoff;
    const int upper = 64 - 2 * bb::popcount(sO);
    return (upper <= alpha) ? upper : kNoStabCutoff;
}

__attribute__((always_inline))
inline int stability_cutoff_nws_1sided_val(uint64_t P, uint64_t O, int alpha,
                                           int empties) noexcept {
    const int thr = (empties >= 0 && empties <= 64) ? STABILITY_THRESHOLD[empties] : 99;
    if (__builtin_expect(alpha < thr, 1)) return kNoStabCutoff;
    if (__builtin_expect((O & 0x8100000000000081ULL) == 0ULL, 1)) return kNoStabCutoff;
    return stability_cutoff_nws_1sided_val_slow(P, O, alpha, empties);
}

__attribute__((always_inline))
inline bool stability_cutoff_nws_1sided(uint64_t P, uint64_t O, int alpha,
                                        int empties, int& out_score) noexcept {
    const int sc = stability_cutoff_nws_1sided_val(P, O, alpha, empties);
    if (sc != kNoStabCutoff) {
        out_score = sc;
        return true;
    }
    return false;
}

inline bool stability_cutoff(uint64_t P, uint64_t O, int alpha, int beta, int& out_score) noexcept {
    return stability_cutoff(P, O, alpha, beta, 64 - bb::popcount(P | O), out_score);
}

} // namespace p2c::search
