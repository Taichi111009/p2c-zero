#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/hash.hpp"
#include "core/thread_pool.hpp"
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

constexpr std::array<uint8_t, 64> make_quadrant_ids() noexcept {
    std::array<uint8_t, 64> arr{};
    for (int sq = 0; sq < 64; ++sq) {
        arr[sq] = static_cast<uint8_t>(((sq >> 2) & 1) | ((sq >> 4) & 2));
    }
    return arr;
}
constexpr std::array<uint8_t, 64> QUADRANT_ID = make_quadrant_ids();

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

inline constexpr int  kGlobalTTMinEmpties   = 11;
inline constexpr int  kGlobalTTMinEmptiesST = 11;
#ifndef P2C_LOCAL_TT_MIN_EMPTIES
#define P2C_LOCAL_TT_MIN_EMPTIES 5
#endif
#ifndef P2C_USE_NEON_RBIT_LAST1
#define P2C_USE_NEON_RBIT_LAST1 0
#endif
#ifndef P2C_EG_STAB4
#define P2C_EG_STAB4 1
#endif
#ifndef P2C_USE_LTT5_NWS
#define P2C_USE_LTT5_NWS 0
#endif
#ifndef P2C_EG_STAB_ONE_SIDED
#define P2C_EG_STAB_ONE_SIDED 1
#endif
#ifndef P2C_SHALLOW_BITMASK_PARITY
#define P2C_SHALLOW_BITMASK_PARITY 1
#endif
#ifndef P2C_FAST_LOCAL_MO
#define P2C_FAST_LOCAL_MO 1
#endif
inline constexpr int  kLocalTTMinEmpties    = P2C_LOCAL_TT_MIN_EMPTIES;
inline constexpr bool kUseNeonRbitLast1     = (P2C_USE_NEON_RBIT_LAST1 != 0);
inline constexpr int  kLocalTTMaxEmpties    = 10;
inline constexpr bool kUseLocalTT5NWS       = (P2C_USE_LTT5_NWS != 0);

__attribute__((always_inline))
inline int eg_stability_cutoff_nws_val(uint64_t P, uint64_t O, int alpha,
                                       int empties) noexcept {
#if P2C_EG_STAB_ONE_SIDED
    return stability_cutoff_nws_1sided_val(P, O, alpha, empties);
#else
    int out_score = 0;
    return stability_cutoff_nws(P, O, alpha, empties, out_score) ? out_score : kNoStabCutoff;
#endif
}

__attribute__((always_inline))
inline bool eg_stability_cutoff_nws(uint64_t P, uint64_t O, int alpha,
                                    int empties, int& out_score) noexcept {
    const int sc = eg_stability_cutoff_nws_val(P, O, alpha, empties);
    if (sc != kNoStabCutoff) {
        out_score = sc;
        return true;
    }
    return false;
}
inline constexpr int  kEtcMinEmpties        = 11;    // 11+e ETC (aligned with kGlobalTTMinEmpties=10)
inline constexpr int  kMoEvalMinEmpties     = 12;   // lowered from 13 (0-ply EGMO3 at 12e+)
inline constexpr int  kMo1PlyMinEmpties     = 16;   // 16+e 1-ply EGMO3 top-6, 21+e all + 2-ply top-6
inline constexpr int  kWarmupMaxDepthCap    = 16;

// Edax JCW SQUARE_VALUE[64] for lexicographic move-ordering tie-breaking
constexpr std::array<int, 64> EG_SQUARE_VALUE = {
    18,  4, 16, 12, 12, 16,  4, 18,
     4,  2,  6,  8,  8,  6,  2,  4,
    16,  6, 14, 10, 10, 14,  6, 16,
    12,  8, 10,  0,  0, 10,  8, 12,
    12,  8, 10,  0,  0, 10,  8, 12,
    16,  6, 14, 10, 10, 14,  6, 16,
     4,  2,  6,  8,  8,  6,  2,  4,
    18,  4, 16, 12, 12, 16,  4, 18
};

constexpr std::array<std::array<uint8_t, 256>, 8> make_count_flip() noexcept {
    std::array<std::array<uint8_t, 256>, 8> t{};
    for (int x = 0; x < 8; ++x) {
        for (int pat = 0; pat < 256; ++pat) {
            int flips = 0;
            int j = x + 1;
            while (j < 8 && ((pat >> j) & 1) == 0) ++j;
            if (j < 8) flips += (j - x - 1);
            j = x - 1;
            while (j >= 0 && ((pat >> j) & 1) == 0) --j;
            if (j >= 0) flips += (x - 1 - j);
            t[x][pat] = static_cast<uint8_t>(flips * 2);
        }
    }
    return t;
}
inline constexpr std::array<std::array<uint8_t, 256>, 8> COUNT_FLIP = make_count_flip();

// 32B single-cacheline metadata for 1-empty leaf evaluation (2 KiB total).
// Layout: 3 x uint64_t (24B) + 6 x uint8_t + 2B pad = exact 32B.
struct alignas(32) LastFlipMaskNeon {
    uint64_t mask_d9;
    uint64_t mask_d7;
    uint64_t neighbor_mask;
    uint8_t  valid_d9;
    uint8_t  valid_d7;
    uint8_t  row;
    uint8_t  col;
    uint8_t  max_flip2; // 2 * sum_{d in 8 dirs, len>=2} (len - 1) in [30..38]
    uint8_t  row_shift; // row << 3 (0, 8, ..., 56)
    uint8_t  pad[2];
};
static_assert(sizeof(LastFlipMaskNeon) == 32, "LastFlipMaskNeon must be 32 bytes");

constexpr std::array<LastFlipMaskNeon, 64> make_last_flip_masks() noexcept {
    constexpr int all_dr[8] = { 0,  0,  1, -1,  1, -1,  1, -1};
    constexpr int all_dc[8] = { 1, -1,  0,  0,  1, -1, -1,  1};
    std::array<LastFlipMaskNeon, 64> arr{};
    for (int sq = 0; sq < 64; ++sq) {
        const int row = sq >> 3;
        const int col = sq & 7;
        uint64_t m_d9 = 0ULL, m_d7 = 0ULL;
        uint8_t  v_d9 = 0u,   v_d7 = 0u;
        for (int r = 0; r < 8; ++r) {
            const int c9 = r - row + col;
            if (c9 >= 0 && c9 < 8) {
                m_d9 |= (1ULL << (r * 8 + c9));
                v_d9 |= static_cast<uint8_t>(1u << c9);
            }
            const int c7 = row + col - r;
            if (c7 >= 0 && c7 < 8) {
                m_d7 |= (1ULL << (r * 8 + c7));
                v_d7 |= static_cast<uint8_t>(1u << c7);
            }
        }
        int max_flips = 0;
        for (int d = 0; d < 8; ++d) {
            int len = 0;
            for (int r = row + all_dr[d], c = col + all_dc[d];
                 r >= 0 && r < 8 && c >= 0 && c < 8;
                 r += all_dr[d], c += all_dc[d]) {
                ++len;
            }
            if (len >= 2) max_flips += (len - 1);
        }
        arr[sq] = LastFlipMaskNeon{
            m_d9, m_d7, FLIP_NEIGHBOR_MASK[sq],
            v_d9, v_d7,
            static_cast<uint8_t>(row),
            static_cast<uint8_t>(col),
            static_cast<uint8_t>(max_flips * 2),
            static_cast<uint8_t>(row << 3),
            {}
        };
    }
    return arr;
}
inline constexpr std::array<LastFlipMaskNeon, 64> LAST_FLIP_MASK = make_last_flip_masks();

constexpr std::array<std::array<uint8_t, 4>, 16> make_parity4_perm() noexcept {
    std::array<std::array<uint8_t, 4>, 16> t{};
    for (int m = 0; m < 16; ++m) {
        int lo = 0, hi = 4;
        for (int i = 0; i < 4; ++i) {
            if ((m >> i) & 1) t[m][lo++] = static_cast<uint8_t>(i);
            else              t[m][--hi] = static_cast<uint8_t>(i);
        }
    }
    return t;
}
inline constexpr std::array<std::array<uint8_t, 4>, 16> PARITY4_PERM = make_parity4_perm();

// A/B switch: true = zero-multiply shift-OR pack (favors ARM64 Neoverse N1 I-pipes),
// false = 64-bit multiply pack (favors x86-64 low instruction count).
#if defined(__aarch64__) || defined(__ARM_NEON)
inline constexpr bool kUseShiftPackLastFlip = true;
#else
inline constexpr bool kUseShiftPackLastFlip = false;
#endif

inline uint8_t pack_col0_u8(uint64_t x) noexcept {
    uint64_t c0 = x & 0x0101010101010101ULL;
    if constexpr (kUseShiftPackLastFlip) {
        c0 |= (c0 >> 7);
        c0 |= (c0 >> 14);
        c0 |= (c0 >> 28);
        return static_cast<uint8_t>(c0);
    } else {
        return static_cast<uint8_t>((c0 * 0x0102040810204080ULL) >> 56);
    }
}

inline uint8_t pack_diag_u8(uint64_t masked_diag) noexcept {
    if constexpr (kUseShiftPackLastFlip) {
        masked_diag |= (masked_diag >> 32);
        masked_diag |= (masked_diag >> 16);
        masked_diag |= (masked_diag >> 8);
        return static_cast<uint8_t>(masked_diag);
    } else {
        return static_cast<uint8_t>((masked_diag * 0x0101010101010101ULL) >> 56);
    }
}

// Phase E21-A: A/B switch between pure-GPR Row-CLZ (true) and Kindergarten LUT (false) for last-1-empty.
inline constexpr bool kUseRowClzLastFlip = false;

struct alignas(64) RowClzLastFlipMasks {
    uint64_t rev_hi[3]; // bit-reversed (+8, +7, +9) rays incl. adjacent square (0 if len < 2)
    uint64_t lo[3];     // (-8, -7, -9) rays incl. adjacent square (0 if len < 2)
    uint8_t  row;
    uint8_t  col;
    uint8_t  max_flip2; // 2 * sum_{d in 8 dirs, len>=2} (len - 1) in [30..38]
    uint8_t  pad[13];
};
static_assert(sizeof(RowClzLastFlipMasks) == 64, "RowClzLastFlipMasks must be 64 bytes");

constexpr std::array<RowClzLastFlipMasks, 64> make_row_clz_masks() noexcept {
    constexpr int hi_dr[3] = { 1,  1,  1};
    constexpr int hi_dc[3] = { 0, -1,  1};
    constexpr int lo_dr[3] = {-1, -1, -1};
    constexpr int lo_dc[3] = { 0,  1, -1};
    constexpr int all_dr[8] = { 0,  0,  1, -1,  1, -1,  1, -1};
    constexpr int all_dc[8] = { 1, -1,  0,  0,  1, -1, -1,  1};

    std::array<RowClzLastFlipMasks, 64> arr{};
    for (int sq = 0; sq < 64; ++sq) {
        const int r0 = sq >> 3;
        const int c0 = sq & 7;
        RowClzLastFlipMasks entry{};
        entry.row = static_cast<uint8_t>(r0);
        entry.col = static_cast<uint8_t>(c0);

        for (int d = 0; d < 3; ++d) {
            uint64_t m_hi = 0ULL;
            int len_hi = 0;
            for (int r = r0 + hi_dr[d], c = c0 + hi_dc[d];
                 r >= 0 && r < 8 && c >= 0 && c < 8;
                 r += hi_dr[d], c += hi_dc[d]) {
                m_hi |= (1ULL << (r * 8 + c));
                ++len_hi;
            }
            entry.rev_hi[d] = (len_hi >= 2) ? bb::detail::bitreverse64_ce(m_hi) : 0ULL;

            uint64_t m_lo = 0ULL;
            int len_lo = 0;
            for (int r = r0 + lo_dr[d], c = c0 + lo_dc[d];
                 r >= 0 && r < 8 && c >= 0 && c < 8;
                 r += lo_dr[d], c += lo_dc[d]) {
                m_lo |= (1ULL << (r * 8 + c));
                ++len_lo;
            }
            entry.lo[d] = (len_lo >= 2) ? m_lo : 0ULL;
        }

        int max_flips = 0;
        for (int d = 0; d < 8; ++d) {
            int len = 0;
            for (int r = r0 + all_dr[d], c = c0 + all_dc[d];
                 r >= 0 && r < 8 && c >= 0 && c < 8;
                 r += all_dr[d], c += all_dc[d]) {
                ++len;
            }
            if (len >= 2) max_flips += (len - 1);
        }
        entry.max_flip2 = static_cast<uint8_t>(max_flips * 2);
        arr[sq] = entry;
    }
    return arr;
}
inline constexpr std::array<RowClzLastFlipMasks, 64> ROW_CLZ_LAST_FLIP_MASK = make_row_clz_masks();

template <bool CheckPassCutoff>
inline int count_last_flip_rowclz_pair(uint64_t P, const RowClzLastFlipMasks& rm,
                                       uint8_t p_row, int h_flips2,
                                       int score, int pass_sc, int alpha) noexcept {
    const int row = static_cast<int>(rm.row);
    const int col = static_cast<int>(rm.col);
    const int hi_bias = row + 1;
    const int lo_bias = 8 - row;

    auto count6 = [&](uint64_t b, uint64_t rb) noexcept -> int {
        const uint64_t h0 = rb & rm.rev_hi[0];
        const uint64_t h1 = rb & rm.rev_hi[1];
        const uint64_t h2 = rb & rm.rev_hi[2];
        const uint64_t l0 = b  & rm.lo[0];
        const uint64_t l1 = b  & rm.lo[1];
        const uint64_t l2 = b  & rm.lo[2];
        int fl = 0;
        if (h0) fl += (__builtin_clzll(h0) >> 3) - hi_bias;
        if (h1) fl += (__builtin_clzll(h1) >> 3) - hi_bias;
        if (h2) fl += (__builtin_clzll(h2) >> 3) - hi_bias;
        if (l0) fl += (__builtin_clzll(l0) >> 3) - lo_bias;
        if (l1) fl += (__builtin_clzll(l1) >> 3) - lo_bias;
        if (l2) fl += (__builtin_clzll(l2) >> 3) - lo_bias;
        return fl << 1;
    };

    const uint64_t rP = bb::rbit64(P);
    const int n_flips2 = h_flips2 + count6(P, rP);
    if (n_flips2 != 0) {
        return score + n_flips2;
    }
    if constexpr (CheckPassCutoff) {
        if (pass_sc <= alpha) {
            return pass_sc;
        }
    } else {
        (void)alpha;
    }
    const uint8_t o_row = static_cast<uint8_t>(~p_row);
    const int o_flips2 = static_cast<int>(COUNT_FLIP[col][o_row]) + count6(~P, ~rP);
    return (o_flips2 != 0) ? (score - 2 - o_flips2) : pass_sc;
}

__attribute__((always_inline))
inline int count_last_flip_lut_opp(const LastFlipMaskNeon& m,
                                   uint8_t p_row, uint8_t p_col,
                                   uint8_t p_d9, uint8_t p_d7,
                                   int score, int pass_sc) noexcept {
    const uint8_t o_row = static_cast<uint8_t>(~p_row);
    const uint8_t o_col = static_cast<uint8_t>(~p_col);
    const uint8_t o_d9  = static_cast<uint8_t>(~p_d9) & m.valid_d9;
    const uint8_t o_d7  = static_cast<uint8_t>(~p_d7) & m.valid_d7;

    const int o_flips2 = static_cast<int>(COUNT_FLIP[m.col][o_row])
                       + static_cast<int>(COUNT_FLIP[m.row][o_col])
                       + static_cast<int>(COUNT_FLIP[m.col][o_d9])
                       + static_cast<int>(COUNT_FLIP[m.col][o_d7]);
    return (o_flips2 != 0) ? (score - 2 - o_flips2) : pass_sc;
}

template <bool CheckPassCutoff>
__attribute__((always_inline))
inline int count_last_flip_lut_pair(uint64_t P, const LastFlipMaskNeon& m,
                                    uint8_t p_row, int h_flips2,
                                    int score, int pass_sc, int alpha) noexcept {
    const int row = static_cast<int>(m.row);
    const int col = static_cast<int>(m.col);

    const uint8_t p_col = pack_col0_u8(P >> col);
    const uint8_t p_d9  = pack_diag_u8(P & m.mask_d9);
    const uint8_t p_d7  = pack_diag_u8(P & m.mask_d7);

    const int n_flips2 = h_flips2
                       + static_cast<int>(COUNT_FLIP[row][p_col])
                       + static_cast<int>(COUNT_FLIP[col][p_d9])
                       + static_cast<int>(COUNT_FLIP[col][p_d7]);
    if (n_flips2 != 0) {
        return score + n_flips2;
    }
    if constexpr (CheckPassCutoff) {
        if (pass_sc <= alpha) {
            return pass_sc;
        }
    } else {
        (void)alpha;
    }
    return count_last_flip_lut_opp(m, p_row, p_col, p_d9, p_d7, score, pass_sc);
}

// Exact 1-empty leaf evaluator for wide-window callers (no pre-cutoffs).
inline int solve_1_exact(uint64_t P, int pos, uint64_t& nodes) noexcept {
    ++nodes;
    const int score   = 2 * bb::popcount(P) - 62;
    const int pass_sc = score - ((score <= 0) ? 2 : 0);
    if constexpr (kUseNeonRbitLast1) {
        return bb::eval_last1_rbit_pair<false>(P, pos, score, pass_sc, -65);
    } else if constexpr (kUseRowClzLastFlip) {
        const RowClzLastFlipMasks& rm = ROW_CLZ_LAST_FLIP_MASK[pos];
        const uint8_t p_row = static_cast<uint8_t>(P >> (static_cast<int>(rm.row) << 3));
        const int h_flips2  = static_cast<int>(COUNT_FLIP[rm.col][p_row]);
        return count_last_flip_rowclz_pair<false>(P, rm, p_row, h_flips2, score, pass_sc, -65);
    } else {
        const LastFlipMaskNeon& m = LAST_FLIP_MASK[pos];
        const uint8_t p_row = static_cast<uint8_t>(P >> m.row_shift);
        const int h_flips2  = static_cast<int>(COUNT_FLIP[m.col][p_row]);
        return count_last_flip_lut_pair<false>(P, m, p_row, h_flips2, score, pass_sc, -65);
    }
}

// Strict Null-Window (beta == alpha + 1) 1-empty evaluator with 4-stage sound fail-soft pre-cutoffs.
__attribute__((always_inline))
inline int solve_1_nws(uint64_t P, int alpha, int pos, uint64_t& nodes) noexcept {
    ++nodes;
    const int score = 2 * bb::popcount(P) - 62;

    if constexpr (kUseNeonRbitLast1) {
        const LastFlipMaskNeon& m = LAST_FLIP_MASK[pos];
        const int ub = score + static_cast<int>(m.max_flip2);
        if (ub <= alpha) return ub;
        const int lb = score - 2 - static_cast<int>(m.max_flip2);
        if (lb > alpha) return lb;
        const int pass_sc = score - ((score <= 0) ? 2 : 0);
        if (pass_sc <= alpha) {
            if (((~P) & m.neighbor_mask) == 0ULL) return pass_sc;
        } else {
            if ((P & m.neighbor_mask) == 0ULL) return pass_sc;
        }
        return bb::eval_last1_rbit_pair<true>(P, pos, score, pass_sc, alpha);
    } else if constexpr (kUseRowClzLastFlip) {
        const RowClzLastFlipMasks& rm = ROW_CLZ_LAST_FLIP_MASK[pos];
        const int ub = score + static_cast<int>(rm.max_flip2);
        if (ub <= alpha) return ub;
        const int lb = score - 2 - static_cast<int>(rm.max_flip2);
        if (lb > alpha) return lb;

        const int pass_sc = score - ((score <= 0) ? 2 : 0);
        const uint64_t nbr = FLIP_NEIGHBOR_MASK[pos];
        if (pass_sc <= alpha) {
            if (((~P) & nbr) == 0ULL) return pass_sc;
        } else {
            if ((P & nbr) == 0ULL) return pass_sc;
        }

        const uint8_t p_row = static_cast<uint8_t>(P >> (static_cast<int>(rm.row) << 3));
        const int h_flips2  = static_cast<int>(COUNT_FLIP[rm.col][p_row]);
        if (score > alpha && h_flips2 != 0) return score + h_flips2;
        return count_last_flip_rowclz_pair<true>(P, rm, p_row, h_flips2, score, pass_sc, alpha);
    } else {
        const LastFlipMaskNeon& m = LAST_FLIP_MASK[pos];

        // Stage 1: max-flip upper bound fail-low
        const int ub = score + static_cast<int>(m.max_flip2);
        if (ub <= alpha) return ub;

        // Stage 2: max-flip lower bound fail-high
        const int lb = score - 2 - static_cast<int>(m.max_flip2);
        if (lb > alpha) return lb;

        // Stage 3: exclusive neighbor-mask pass/no-flip pre-cutoff (covers score==0, alpha==-1)
        const int pass_sc = score - ((score <= 0) ? 2 : 0);
        const uint64_t nbr_bits = (pass_sc <= alpha) ? ((~P) & m.neighbor_mask) : (P & m.neighbor_mask);
        if (nbr_bits == 0ULL) return pass_sc;

        // Stage 4: horizontal 1-row quick fail-high
        const uint8_t p_row = static_cast<uint8_t>(P >> m.row_shift);
        const int h_flips2  = static_cast<int>(COUNT_FLIP[m.col][p_row]);
        if (score > alpha && h_flips2 != 0) return score + h_flips2;

        return count_last_flip_lut_pair<true>(P, m, p_row, h_flips2, score, pass_sc, alpha);
    }
}

inline int solve_1_neon(uint64_t P, int alpha, int pos, uint64_t& nodes) noexcept {
    return solve_1_nws(P, alpha, pos, nodes);
}

inline int last1(uint64_t P, uint64_t, int sq, uint64_t& nodes) noexcept {
    return solve_1_exact(P, sq, nodes);
}

// Cold out-of-line pass helper for last2_nws (P had 0 moves: O plays inline, else double-pass).
__attribute__((noinline, cold))
inline int last2_nws_pass(uint64_t P, uint64_t O, int alpha,
                          int sq1, int sq2, uint64_t& nodes) noexcept {
    ++nodes;
    int best_o = -65;
    const bb::FastFlipContext fctx_o(O, P);
    if ((P & FLIP_NEIGHBOR_MASK[sq1]) != 0ULL) {
        const uint64_t ofl1 = fctx_o.calc_flip_unchecked(sq1);
        if (ofl1 != 0ULL) {
            best_o = -solve_1_nws(P ^ ofl1, -alpha - 1, sq2, nodes);
            if (best_o > alpha) return best_o;
        }
    }
    if ((P & FLIP_NEIGHBOR_MASK[sq2]) != 0ULL) {
        const uint64_t ofl2 = fctx_o.calc_flip_unchecked(sq2);
        if (ofl2 != 0ULL) {
            const int sc_o = -solve_1_nws(P ^ ofl2, -alpha - 1, sq1, nodes);
            return (sc_o > best_o) ? sc_o : best_o;
        }
    }
    if (best_o > -65) {
        return best_o;
    }
    return final_disc_diff(O, P);
}

// Pure NWS last2 (returns O-perspective, minimizes against alpha; beta = alpha + 1).
// Hot path keeps only P's moves; cold pass path is out-of-line to halve L1I footprint.
inline int last2_nws(uint64_t P, uint64_t O, int alpha,
                     int sq1, int sq2, uint64_t& nodes) noexcept {
    if (__builtin_expect((O & (FLIP_NEIGHBOR_MASK[sq1] | FLIP_NEIGHBOR_MASK[sq2])) == 0ULL, 0)) {
        ++nodes;
        return last2_nws_pass(P, O, alpha, sq1, sq2, nodes);
    }
    ++nodes;
    const bb::FastFlipContext fctx(P, O);
    int best = 65;

    if ((O & FLIP_NEIGHBOR_MASK[sq1]) != 0ULL) {
        const uint64_t fl1 = fctx.calc_flip_unchecked(sq1);
        if (fl1 != 0ULL) {
            best = solve_1_nws(O ^ fl1, alpha, sq2, nodes);
            if (best <= alpha) return best;
        }
    }

    if ((O & FLIP_NEIGHBOR_MASK[sq2]) != 0ULL) {
        const uint64_t fl2 = fctx.calc_flip_unchecked(sq2);
        if (fl2 != 0ULL) {
            const int sc = solve_1_nws(O ^ fl2, alpha, sq1, nodes);
            return (sc < best) ? sc : best;
        }
    }

    if (__builtin_expect(best < 65, 1)) {
        return best;
    }
    return last2_nws_pass(P, O, alpha, sq1, sq2, nodes);
}

// Cold out-of-line pass helper for last3_nws (called when caller passed, so double-pass terminates).
__attribute__((noinline, cold))
inline int last3_nws_after_pass(uint64_t P, uint64_t O, int alpha,
                                int s0, int s1, int s2,
                                uint8_t parity, uint64_t& nodes) noexcept {
    ++nodes;
    const bb::FastFlipContext fctx(P, O);
    int best = -65;

    if ((O & FLIP_NEIGHBOR_MASK[s0]) != 0ULL) {
        const uint64_t fl0 = fctx.calc_flip_unchecked(s0);
        if (fl0 != 0ULL) {
            best = last2_nws(O ^ fl0, P ^ fl0 ^ (1ULL << s0), alpha, s1, s2, nodes);
            if (best > alpha) return best;
        }
    }
    if ((O & FLIP_NEIGHBOR_MASK[s1]) != 0ULL) {
        const uint64_t fl1 = fctx.calc_flip_unchecked(s1);
        if (fl1 != 0ULL) {
            const int sc = last2_nws(O ^ fl1, P ^ fl1 ^ (1ULL << s1), alpha, s0, s2, nodes);
            if (sc > best) {
                best = sc;
                if (best > alpha) return best;
            }
        }
    }
    if ((O & FLIP_NEIGHBOR_MASK[s2]) != 0ULL) {
        const uint64_t fl2 = fctx.calc_flip_unchecked(s2);
        if (fl2 != 0ULL) {
            const int sc = last2_nws(O ^ fl2, P ^ fl2 ^ (1ULL << s2), alpha, s0, s1, nodes);
            return (sc > best) ? sc : best;
        }
    }
    if (best > -65) {
        return best;
    }
    (void)parity;
    const int diff = 2 * bb::popcount(P) - 61;
    return (diff > 0) ? (diff + 3) : (diff - 3);
}

// Pure NWS last3 (returns P-perspective, maximizes against alpha; beta = alpha + 1).
// Minimal-comparison odd-parity ordering; no passed-loop overhead on hot path.
inline int last3_nws(uint64_t P, uint64_t O, int alpha,
                     int sq1, int sq2, int sq3,
                     uint8_t parity, uint64_t& nodes) noexcept {
    ++nodes;
    const bool p1 = (parity & QUADRANT_BIT[sq1]) != 0;
    const bool p2 = (parity & QUADRANT_BIT[sq2]) != 0;
    const int s[3] = {
        p1 ? sq1 : (p2 ? sq2 : sq3),
        p1 ? (p2 ? sq2 : sq3) : sq1,
        p1 ? (p2 ? sq3 : sq2) : (p2 ? sq3 : sq2)
    };

    const bb::FastFlipContext fctx(P, O);
    int best = -65;

    if ((O & FLIP_NEIGHBOR_MASK[s[0]]) != 0ULL) {
        const uint64_t fl0 = fctx.calc_flip_unchecked(s[0]);
        if (fl0 != 0ULL) {
            best = last2_nws(O ^ fl0, P ^ fl0 ^ (1ULL << s[0]), alpha, s[1], s[2], nodes);
            if (best > alpha) return best;
        }
    }

    if ((O & FLIP_NEIGHBOR_MASK[s[1]]) != 0ULL) {
        const uint64_t fl1 = fctx.calc_flip_unchecked(s[1]);
        if (fl1 != 0ULL) {
            const int sc = last2_nws(O ^ fl1, P ^ fl1 ^ (1ULL << s[1]), alpha, s[0], s[2], nodes);
            if (sc > best) {
                best = sc;
                if (best > alpha) return best;
            }
        }
    }

    if ((O & FLIP_NEIGHBOR_MASK[s[2]]) != 0ULL) {
        const uint64_t fl2 = fctx.calc_flip_unchecked(s[2]);
        if (fl2 != 0ULL) {
            const int sc = last2_nws(O ^ fl2, P ^ fl2 ^ (1ULL << s[2]), alpha, s[0], s[1], nodes);
            return (sc > best) ? sc : best;
        }
    }

    if (__builtin_expect(best > -65, 1)) {
        return best;
    }
    return -last3_nws_after_pass(O, P, -alpha - 1, s[0], s[1], s[2], parity, nodes);
}

// Cold out-of-line pass helper for last4_nws (called when caller passed, so double-pass terminates).
__attribute__((noinline, cold))
inline int last4_nws_after_pass(uint64_t P, uint64_t O, int alpha,
                                int o0, int o1, int o2, int o3,
                                uint8_t parity, uint64_t& nodes) noexcept {
    if (alpha >= 64) return 64;
    if (alpha < -64) return -64;
    if constexpr (P2C_EG_STAB4 != 0 && STABILITY_THRESHOLD[4] < 65) {
        int stab_sc = 0;
        if (eg_stability_cutoff_nws(O, P, alpha, 4, stab_sc)) {
            return stab_sc;
        }
    }
    ++nodes;
    const bb::FastFlipContext fctx(P, O);
    int best = 65;
    const int ord[4] = {o0, o1, o2, o3};
    for (int i = 0; i < 4; ++i) {
        const int sq = ord[i];
        if ((O & FLIP_NEIGHBOR_MASK[sq]) != 0ULL) {
            const uint64_t fl = fctx.calc_flip_unchecked(sq);
            if (fl != 0ULL) {
                const int r0 = ord[(i == 0) ? 1 : 0];
                const int r1 = ord[(i <= 1) ? 2 : 1];
                const int r2 = ord[(i <= 2) ? 3 : 2];
                const int sc = last3_nws(O ^ fl, P ^ fl ^ (1ULL << sq), alpha, r0, r1, r2,
                                         static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]), nodes);
                if (sc < best) {
                    best = sc;
                    if (best <= alpha) return best;
                }
            }
        }
    }
    if (best < 65) {
        return best;
    }
    return final_disc_diff(O, P);
}

// Pure NWS last4 (returns O-perspective, minimizes against alpha; beta = alpha + 1).
// O(1) parity perm + deferred lone-quadrant priority.
inline int last4_nws_packed(uint64_t P, uint64_t O, int alpha,
                            uint64_t sq_par, uint64_t& nodes) noexcept {
    if (alpha >= 64) return 64;
    if (alpha < -64) return -64;
    if constexpr (P2C_EG_STAB4 != 0 && STABILITY_THRESHOLD[4] < 65) {
        const int stab_sc = eg_stability_cutoff_nws_val(O, P, alpha, 4);
        if (stab_sc != kNoStabCutoff) {
            return stab_sc;
        }
    }

    ++nodes;
    const uint32_t packed = static_cast<uint32_t>(sq_par);
    const uint8_t  parity = static_cast<uint8_t>(sq_par >> 32);
    const int sq1 = static_cast<int>(packed & 0xFFu);
    const int sq2 = static_cast<int>((packed >> 8) & 0xFFu);
    const int sq3 = static_cast<int>((packed >> 16) & 0xFFu);
    const int sq4 = static_cast<int>(packed >> 24);
    const int pm = ((parity & QUADRANT_BIT[sq1]) ? 1 : 0)
                 | ((parity & QUADRANT_BIT[sq2]) ? 2 : 0)
                 | ((parity & QUADRANT_BIT[sq3]) ? 4 : 0)
                 | ((parity & QUADRANT_BIT[sq4]) ? 8 : 0);
    const auto& perm = PARITY4_PERM[pm];
    int o0 = static_cast<int>((packed >> (perm[0] << 3)) & 0xFFu);
    int o1 = static_cast<int>((packed >> (perm[1] << 3)) & 0xFFu);
    int o2 = static_cast<int>((packed >> (perm[2] << 3)) & 0xFFu);
    int o3 = static_cast<int>((packed >> (perm[3] << 3)) & 0xFFu);
    if (pm == 15) {
        const uint8_t q0 = QUADRANT_ID[o0];
        const uint8_t q1 = QUADRANT_ID[o1];
        const uint8_t q2 = QUADRANT_ID[o2];
        if (q0 == q1) {
            if (q2 != q0)                  std::swap(o0, o2);
            else if (QUADRANT_ID[o3] != q0) std::swap(o0, o3);
        } else if (q0 == q2) {
            std::swap(o0, o1);
        }
    }

    const bb::FastFlipContext fctx(P, O);
    int best = 65;

    if ((O & FLIP_NEIGHBOR_MASK[o0]) != 0ULL) {
        const uint64_t fl = fctx.calc_flip_unchecked(o0);
        if (fl != 0ULL) {
            best = last3_nws(O ^ fl, P ^ fl ^ (1ULL << o0), alpha, o1, o2, o3,
                             static_cast<uint8_t>(parity ^ QUADRANT_BIT[o0]), nodes);
            if (best <= alpha) return best;
        }
    }

    if ((O & FLIP_NEIGHBOR_MASK[o1]) != 0ULL) {
        const uint64_t fl = fctx.calc_flip_unchecked(o1);
        if (fl != 0ULL) {
            const int sc = last3_nws(O ^ fl, P ^ fl ^ (1ULL << o1), alpha, o0, o2, o3,
                                     static_cast<uint8_t>(parity ^ QUADRANT_BIT[o1]), nodes);
            if (sc < best) {
                best = sc;
                if (best <= alpha) return best;
            }
        }
    }

    if ((O & FLIP_NEIGHBOR_MASK[o2]) != 0ULL) {
        const uint64_t fl = fctx.calc_flip_unchecked(o2);
        if (fl != 0ULL) {
            const int sc = last3_nws(O ^ fl, P ^ fl ^ (1ULL << o2), alpha, o0, o1, o3,
                                     static_cast<uint8_t>(parity ^ QUADRANT_BIT[o2]), nodes);
            if (sc < best) {
                best = sc;
                if (best <= alpha) return best;
            }
        }
    }

    if ((O & FLIP_NEIGHBOR_MASK[o3]) != 0ULL) {
        const uint64_t fl = fctx.calc_flip_unchecked(o3);
        if (fl != 0ULL) {
            const int sc = last3_nws(O ^ fl, P ^ fl ^ (1ULL << o3), alpha, o0, o1, o2,
                                     static_cast<uint8_t>(parity ^ QUADRANT_BIT[o3]), nodes);
            if (sc < best) best = sc;
        }
    }

    if (__builtin_expect(best < 65, 1)) {
        return best;
    }
    return -last4_nws_after_pass(O, P, -alpha - 1, o0, o1, o2, o3, parity, nodes);
}

inline int last4_nws(uint64_t P, uint64_t O, int alpha,
                     int sq1, int sq2, int sq3, int sq4,
                     uint8_t parity, uint64_t& nodes,
                     uint32_t lone_mask = 0u) noexcept {
    if (lone_mask == 0u) {
        const uint64_t sq_par = static_cast<uint64_t>(static_cast<uint32_t>(sq1)
                                    | (static_cast<uint32_t>(sq2) << 8)
                                    | (static_cast<uint32_t>(sq3) << 16)
                                    | (static_cast<uint32_t>(sq4) << 24))
                              | (static_cast<uint64_t>(parity) << 32);
        return last4_nws_packed(P, O, alpha, sq_par, nodes);
    }
    if (alpha >= 64) return 64;
    if (alpha < -64) return -64;
    if constexpr (P2C_EG_STAB4 != 0 && STABILITY_THRESHOLD[4] < 65) {
        const int stab_sc = eg_stability_cutoff_nws_val(O, P, alpha, 4);
        if (stab_sc != kNoStabCutoff) {
            return stab_sc;
        }
    }

    ++nodes;
    const uint32_t packed = static_cast<uint32_t>(sq1)
                          | (static_cast<uint32_t>(sq2) << 8)
                          | (static_cast<uint32_t>(sq3) << 16)
                          | (static_cast<uint32_t>(sq4) << 24);
    const int pm = ((parity & QUADRANT_BIT[sq1]) ? 1 : 0)
                 | ((parity & QUADRANT_BIT[sq2]) ? 2 : 0)
                 | ((parity & QUADRANT_BIT[sq3]) ? 4 : 0)
                 | ((parity & QUADRANT_BIT[sq4]) ? 8 : 0);
    const auto& perm = PARITY4_PERM[pm];
    int o0 = static_cast<int>((packed >> (perm[0] << 3)) & 0xFFu);
    int o1 = static_cast<int>((packed >> (perm[1] << 3)) & 0xFFu);
    int o2 = static_cast<int>((packed >> (perm[2] << 3)) & 0xFFu);
    int o3 = static_cast<int>((packed >> (perm[3] << 3)) & 0xFFu);
    if (pm == 15) {
        // Only 3+1 partition can have a lone 1-empty quadrant mixed with a 3-empty quadrant.
        if (lone_mask != 0u) {
            if ((lone_mask & QUADRANT_BIT[o0]) == 0u) {
                if (lone_mask & QUADRANT_BIT[o1])      std::swap(o0, o1);
                else if (lone_mask & QUADRANT_BIT[o2]) std::swap(o0, o2);
                else if (lone_mask & QUADRANT_BIT[o3]) std::swap(o0, o3);
            }
        } else {
            const uint8_t q0 = QUADRANT_ID[o0];
            const uint8_t q1 = QUADRANT_ID[o1];
            const uint8_t q2 = QUADRANT_ID[o2];
            if (q0 == q1) {
                if (q2 != q0)                  std::swap(o0, o2);
                else if (QUADRANT_ID[o3] != q0) std::swap(o0, o3);
            } else if (q0 == q2) {
                std::swap(o0, o1);
            }
        }
    }

    const bb::FastFlipContext fctx(P, O);
    int best = 65;

    if ((O & FLIP_NEIGHBOR_MASK[o0]) != 0ULL) {
        const uint64_t fl = fctx.calc_flip_unchecked(o0);
        if (fl != 0ULL) {
            best = last3_nws(O ^ fl, P ^ fl ^ (1ULL << o0), alpha, o1, o2, o3,
                             static_cast<uint8_t>(parity ^ QUADRANT_BIT[o0]), nodes);
            if (best <= alpha) return best;
        }
    }

    if ((O & FLIP_NEIGHBOR_MASK[o1]) != 0ULL) {
        const uint64_t fl = fctx.calc_flip_unchecked(o1);
        if (fl != 0ULL) {
            const int sc = last3_nws(O ^ fl, P ^ fl ^ (1ULL << o1), alpha, o0, o2, o3,
                                     static_cast<uint8_t>(parity ^ QUADRANT_BIT[o1]), nodes);
            if (sc < best) {
                best = sc;
                if (best <= alpha) return best;
            }
        }
    }

    if ((O & FLIP_NEIGHBOR_MASK[o2]) != 0ULL) {
        const uint64_t fl = fctx.calc_flip_unchecked(o2);
        if (fl != 0ULL) {
            const int sc = last3_nws(O ^ fl, P ^ fl ^ (1ULL << o2), alpha, o0, o1, o3,
                                     static_cast<uint8_t>(parity ^ QUADRANT_BIT[o2]), nodes);
            if (sc < best) {
                best = sc;
                if (best <= alpha) return best;
            }
        }
    }

    if ((O & FLIP_NEIGHBOR_MASK[o3]) != 0ULL) {
        const uint64_t fl = fctx.calc_flip_unchecked(o3);
        if (fl != 0ULL) {
            const int sc = last3_nws(O ^ fl, P ^ fl ^ (1ULL << o3), alpha, o0, o1, o2,
                                     static_cast<uint8_t>(parity ^ QUADRANT_BIT[o3]), nodes);
            if (sc < best) best = sc;
        }
    }

    if (__builtin_expect(best < 65, 1)) {
        return best;
    }
    return -last4_nws_after_pass(O, P, -alpha - 1, o0, o1, o2, o3, parity, nodes);
}

// Alternating Min/Max last2 (full-window [alpha, beta] fallback; returns O-perspective).
inline int last2_min(uint64_t P, uint64_t O, int alpha, int beta,
                     int sq1, int sq2, bool passed, uint64_t& nodes) noexcept {
    if (beta == alpha + 1 && !passed) {
        return last2_nws(P, O, alpha, sq1, sq2, nodes);
    }
    ++nodes;
    int best = 65;

    if ((O & FLIP_NEIGHBOR_MASK[sq1]) != 0ULL) {
        const uint64_t fl1 = bb::calc_flip_unchecked(P, O, sq1);
        if (fl1 != 0ULL) {
            best = solve_1_exact(O ^ fl1, sq2, nodes);
            if (best <= alpha) return best;
            if (best < beta) beta = best;
        }
    }

    if ((O & FLIP_NEIGHBOR_MASK[sq2]) != 0ULL) {
        const uint64_t fl2 = bb::calc_flip_unchecked(P, O, sq2);
        if (fl2 != 0ULL) {
            const int sc = solve_1_exact(O ^ fl2, sq1, nodes);
            if (sc < best) best = sc;
            return best;
        }
    }

    if (best < 65) {
        return best;
    }
    if (passed) {
        return final_disc_diff(O, P);
    }
    return -last2_min(O, P, -beta, -alpha, sq1, sq2, true, nodes);
}

// Alternating Min/Max last3 (full-window [alpha, beta] fallback; returns P-perspective).
inline int last3_max(uint64_t P, uint64_t O, int alpha, int beta,
                     int sq1, int sq2, int sq3,
                     uint8_t parity, bool passed, uint64_t& nodes) noexcept {
    if (beta == alpha + 1) {
        return passed
            ? last3_nws_after_pass(P, O, alpha, sq1, sq2, sq3, parity, nodes)
            : last3_nws(P, O, alpha, sq1, sq2, sq3, parity, nodes);
    }
    ++nodes;
    const bool p1 = (parity & QUADRANT_BIT[sq1]) != 0;
    const bool p2 = (parity & QUADRANT_BIT[sq2]) != 0;
    const int s[3] = {
        p1 ? sq1 : (p2 ? sq2 : sq3),
        p1 ? (p2 ? sq2 : sq3) : sq1,
        p1 ? (p2 ? sq3 : sq2) : (p2 ? sq3 : sq2)
    };

    int best = -65;

    if ((O & FLIP_NEIGHBOR_MASK[s[0]]) != 0ULL) {
        const uint64_t fl0 = bb::calc_flip_unchecked(P, O, s[0]);
        if (fl0 != 0ULL) {
            best = last2_min(O ^ fl0, P ^ fl0 ^ (1ULL << s[0]), alpha, beta, s[1], s[2], false, nodes);
            if (best >= beta) return best;
            if (best > alpha) alpha = best;
        }
    }

    if ((O & FLIP_NEIGHBOR_MASK[s[1]]) != 0ULL) {
        const uint64_t fl1 = bb::calc_flip_unchecked(P, O, s[1]);
        if (fl1 != 0ULL) {
            const int sc = last2_min(O ^ fl1, P ^ fl1 ^ (1ULL << s[1]), alpha, beta, s[0], s[2], false, nodes);
            if (sc > best) {
                best = sc;
                if (best >= beta) return best;
                if (best > alpha) alpha = best;
            }
        }
    }

    if ((O & FLIP_NEIGHBOR_MASK[s[2]]) != 0ULL) {
        const uint64_t fl2 = bb::calc_flip_unchecked(P, O, s[2]);
        if (fl2 != 0ULL) {
            const int sc = last2_min(O ^ fl2, P ^ fl2 ^ (1ULL << s[2]), alpha, beta, s[0], s[1], false, nodes);
            if (sc > best) best = sc;
            return best;
        }
    }

    if (best > -65) {
        return best;
    }
    if (passed) {
        const int diff = 2 * bb::popcount(P) - 61;
        return (diff > 0) ? (diff + 3) : (diff - 3);
    }
    return -last3_max(O, P, -beta, -alpha, s[0], s[1], s[2], parity, true, nodes);
}

// Alternating Min/Max last4 (full-window [alpha, beta] fallback; returns O-perspective).
inline int last4_min(uint64_t P, uint64_t O, int alpha, int beta,
                     int sq1, int sq2, int sq3, int sq4,
                     uint8_t parity, bool passed, uint64_t& nodes) noexcept {
    if (beta == alpha + 1) {
        return passed
            ? last4_nws_after_pass(P, O, alpha, sq1, sq2, sq3, sq4, parity, nodes)
            : last4_nws(P, O, alpha, sq1, sq2, sq3, sq4, parity, nodes);
    }
    if constexpr (P2C_EG_STAB4 != 0 && STABILITY_THRESHOLD[4] < 65) {
        int stab_sc = 0;
        if (stability_cutoff(O, P, alpha, beta, 4, stab_sc)) {
            return stab_sc;
        }
    }

    ++nodes;
    const int raw[4] = {sq1, sq2, sq3, sq4};
    const int pm = ((parity & QUADRANT_BIT[sq1]) ? 1 : 0)
                 | ((parity & QUADRANT_BIT[sq2]) ? 2 : 0)
                 | ((parity & QUADRANT_BIT[sq3]) ? 4 : 0)
                 | ((parity & QUADRANT_BIT[sq4]) ? 8 : 0);
    const auto& perm = PARITY4_PERM[pm];
    const int ord[4] = {raw[perm[0]], raw[perm[1]], raw[perm[2]], raw[perm[3]]};

    int best = 65;
    for (int i = 0; i < 4; ++i) {
        const int sq = ord[i];
        if ((O & FLIP_NEIGHBOR_MASK[sq]) != 0ULL) {
            const uint64_t fl = bb::calc_flip_unchecked(P, O, sq);
            if (fl != 0ULL) {
                const int r0 = ord[(i == 0) ? 1 : 0];
                const int r1 = ord[(i <= 1) ? 2 : 1];
                const int r2 = ord[(i <= 2) ? 3 : 2];
                const int sc = last3_max(
                    O ^ fl, P ^ fl ^ (1ULL << sq), alpha, beta, r0, r1, r2,
                    static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]), false, nodes
                );
                if (sc < best) {
                    best = sc;
                    if (best <= alpha) return best;
                    if (best < beta) beta = best;
                }
            }
        }
    }

    if (best < 65) {
        return best;
    }
    if (passed) {
        return final_disc_diff(O, P);
    }
    return -last4_min(O, P, -beta, -alpha, sq1, sq2, sq3, sq4, parity, true, nodes);
}

// Phase E16-A: 64-bit register-packed empty-square list (8 bytes = up to 8 squares,
// sorted by EG_SQUARE_VALUE descending) + 16-bit 4-nibble quadrant counter.
inline constexpr std::array<uint64_t, 8> kRemoveLoMask = {
    0x0000000000000000ULL,
    0x00000000000000FFULL,
    0x000000000000FFFFULL,
    0x0000000000FFFFFFULL,
    0x00000000FFFFFFFFULL,
    0x000000FFFFFFFFFFULL,
    0x0000FFFFFFFFFFFFULL,
    0x00FFFFFFFFFFFFFFULL
};

constexpr std::array<uint16_t, 64> make_quadrant_dec() noexcept {
    std::array<uint16_t, 64> arr{};
    for (int sq = 0; sq < 64; ++sq) {
        arr[sq] = static_cast<uint16_t>(1u << (4u * QUADRANT_ID[sq]));
    }
    return arr;
}
inline constexpr std::array<uint16_t, 64> QUADRANT_DEC = make_quadrant_dec();

inline uint64_t remove_empty_64(uint64_t el, int idx) noexcept {
    const uint64_t lo = kRemoveLoMask[idx];
    return (el & lo) | ((el >> 8) & ~lo);
}

inline int find_empty_idx_64(uint64_t el, int sq) noexcept {
    const uint64_t diff  = el ^ (static_cast<uint64_t>(static_cast<uint8_t>(sq)) * 0x0101010101010101ULL);
    const uint64_t match = (diff - 0x0101010101010101ULL) & ~diff & 0x8080808080808080ULL;
    assert(match != 0ULL);
    return bb::ctz(match) >> 3;
}

inline void decode_qcnt_masks(uint32_t qcnt, uint32_t& odd_mask, uint32_t& lone_mask) noexcept {
    odd_mask = ((qcnt & 0x0001u)     ) | ((qcnt & 0x0010u) >> 3)
             | ((qcnt & 0x0100u) >> 6) | ((qcnt & 0x1000u) >> 9);
    const uint32_t d  = qcnt ^ 0x1111u;
    uint32_t nz       = d | (d >> 2);
    nz                = (nz | (nz >> 1)) & 0x1111u;
    const uint32_t ln = nz ^ 0x1111u;
    lone_mask = ((ln & 0x0001u)     ) | ((ln & 0x0010u) >> 3)
              | ((ln & 0x0100u) >> 6) | ((ln & 0x1000u) >> 9);
}

inline void build_empties_64(uint64_t emp_mask, uint64_t& out_el, uint32_t& out_qcnt) noexcept {
    uint8_t sq[8];
    int n = 0;
    uint32_t qcnt = 0u;
    uint64_t m = emp_mask;
    while (m && n < 8) {
        const int s = bb::ctz(m);
        m &= (m - 1);
        qcnt += QUADRANT_DEC[s];
        const int v = EG_SQUARE_VALUE[s];
        int j = n - 1;
        while (j >= 0 && EG_SQUARE_VALUE[sq[j]] < v) {
            sq[j + 1] = sq[j];
            --j;
        }
        sq[j + 1] = static_cast<uint8_t>(s);
        ++n;
    }
    uint64_t el = 0ULL;
    for (int i = n - 1; i >= 0; --i) {
        el = (el << 8) | static_cast<uint64_t>(sq[i]);
    }
    out_el   = el;
    out_qcnt = qcnt;
}

inline int dispatch_last_le4(uint64_t P, uint64_t O, int alpha, int beta,
                             uint8_t parity, int empties, uint64_t& nodes) noexcept {
    uint64_t emp = ~(P | O);
    if (empties == 4) {
        int s0 = bb::ctz(emp); emp &= (emp - 1);
        int s1 = bb::ctz(emp); emp &= (emp - 1);
        int s2 = bb::ctz(emp); emp &= (emp - 1);
        int s3 = bb::ctz(emp);
        if (beta == alpha + 1) {
            return -last4_nws(P, O, -beta, s0, s1, s2, s3, parity, nodes);
        }
        return -last4_min(P, O, -beta, -alpha, s0, s1, s2, s3, parity, false, nodes);
    }
    if (empties == 3) {
        int s0 = bb::ctz(emp); emp &= (emp - 1);
        int s1 = bb::ctz(emp); emp &= (emp - 1);
        int s2 = bb::ctz(emp);
        if (beta == alpha + 1) {
            return last3_nws(P, O, alpha, s0, s1, s2, parity, nodes);
        }
        return last3_max(P, O, alpha, beta, s0, s1, s2, parity, false, nodes);
    }
    if (empties == 2) {
        int s0 = bb::ctz(emp); emp &= (emp - 1);
        int s1 = bb::ctz(emp);
        if (beta == alpha + 1) {
            return -last2_nws(P, O, -beta, s0, s1, nodes);
        }
        return -last2_min(P, O, -beta, -alpha, s0, s1, false, nodes);
    }
    if (empties == 1) {
        return (beta == alpha + 1) ? solve_1_nws(P, alpha, bb::ctz(emp), nodes)
                                   : solve_1_exact(P, bb::ctz(emp), nodes);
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
    score += (bb::popcount_corners(P) - bb::popcount_corners(O)) * 36;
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

    int stab_score = 0;
    if (stability_cutoff(P, O, alpha, beta, empties, stab_score)) {
        return stab_score;
    }

    // empties == 7..9: lightweight 1-ply Fastest-First (no TT writes!)
    if (empties >= 7 && (moves & (moves - 1)) != 0ULL) {
        struct Entry79 {
            uint64_t cP;
            uint64_t cO;
            int key_score;
            uint8_t sq;
        };
        Entry79 list[MAX_MOVES];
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

    // empties == 5..6 (or single move at 7..9): odd-quadrant parity x 3-tier static priority
    const uint64_t odd_mask = PARITY_MASK[parity];
    const uint64_t phases[2] = {moves & odd_mask, moves & ~odd_mask};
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
            MoveEntry list[MAX_MOVES];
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
                                    bb::popcount_corners(opp_moves);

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
            MoveEntry list[MAX_MOVES];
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
                                    bb::popcount_corners(opp_moves);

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

// Phase E16-A: Hybrid L2-resident Thread-Local Endgame TT for 7..10e (112 KiB, 10.9% of 1 MiB L2):
//   - 7e:    1,024 buckets x 1-way x 16B = 16 KiB (direct-mapped, 1 load + 1 compare)
//   - 8..10e: 3 x 1,024 buckets x 2-way x 16B = 96 KiB (branchless 2-way probe, minimal-branch store)
// Game-persistent (exact endgame bounds are mathematically invariant across moves; gen_ removed).
struct alignas(16) LocalTTEntry {
    uint64_t key         = 0ULL; // 0ULL = empty sentinel
    int8_t   lo          = -65;
    int8_t   hi          = 65;
    uint8_t  best_move   = MOVE_NONE;
    uint8_t  second_move = MOVE_NONE;
    uint8_t  pad[4]{};
};
static_assert(sizeof(LocalTTEntry) == 16, "LocalTTEntry must be 16 bytes");

struct alignas(32) LocalTTBucket {
    LocalTTEntry way[2]{};
};
static_assert(sizeof(LocalTTBucket) == 32, "LocalTTBucket must be 32 bytes");

class alignas(64) LocalEndgameTT {
public:
    static constexpr size_t kBuckets5   = 64u;
    static constexpr size_t kBuckets56  = 4096u;
    static constexpr size_t kMask56     = kBuckets56 - 1u;
    static constexpr size_t kBuckets7   = 4096u;
    static constexpr size_t kMask7      = kBuckets7 - 1u;
    static constexpr size_t kBuckets810 = 2048u;
    static constexpr size_t kMask810    = kBuckets810 - 1u;
    static constexpr int    kTiers810   = 2; // empties 8..9
    static constexpr size_t kBuckets10  = 16384u;
    static constexpr size_t kMask10     = kBuckets10 - 1u;

    LocalEndgameTT() noexcept { clear(); }

    // Phase E22-B: Dual-mode sizing (compact=true: active mask subset ~112 KiB for selective-EG leaves;
    // compact=false: full 480 KiB [56:4096 + 7:4096 + 8..9:2*2048 + 10:16384 buckets * 16B] for exact endgame).
    void set_compact_mode(bool compact) noexcept {
        compact_mode_ = compact;
        mask56_  = compact ? 1023u : kMask56;
        mask7_   = compact ? 1023u : kMask7;
        mask810_ = compact ?  511u : kMask810;
        mask10_  = compact ?  511u : kMask10;
    }

    bool is_compact() const noexcept { return compact_mode_; }

    static inline uint64_t normalize_key(uint64_t k) noexcept {
        return (k == 0ULL) ? 1ULL : k;
    }

    void clear() noexcept {
        auto reset_e = [](LocalTTEntry& e) noexcept {
            e.key         = 0ULL;
            e.lo          = -65;
            e.hi          = 65;
            e.best_move   = MOVE_NONE;
            e.second_move = MOVE_NONE;
        };
        for (auto& e : table5_) reset_e(e);
        for (auto& e : table6_) reset_e(e);
        for (auto& e : table7_) reset_e(e);
        for (auto& b : table10_) { reset_e(b.way[0]); reset_e(b.way[1]); }
        for (int s = 0; s < kTiers810; ++s) {
            for (auto& b : table810_[s]) {
                reset_e(b.way[0]);
                reset_e(b.way[1]);
            }
        }
        for (int e = 0; e < 32; ++e) {
            killers_[e][0] = MOVE_NONE;
            killers_[e][1] = MOVE_NONE;
        }
    }

    void record_killer(int empties, uint8_t sq) noexcept {
        if (empties >= 11 && empties < 32 && sq < 64 && killers_[empties][0] != sq) {
            killers_[empties][1] = killers_[empties][0];
            killers_[empties][0] = sq;
        }
    }

    uint8_t killer0(int empties) const noexcept {
        return (empties >= 11 && empties < 32) ? killers_[empties][0] : MOVE_NONE;
    }

    uint8_t killer1(int empties) const noexcept {
        return (empties >= 11 && empties < 32) ? killers_[empties][1] : MOVE_NONE;
    }

    __attribute__((always_inline))
    inline bool probe6(uint64_t key, int& lo, int& hi, uint8_t& best_m) const noexcept {
        const uint64_t k = normalize_key(key);
        const size_t idx56 = static_cast<size_t>((k >> 1) & mask56_);
        const LocalTTEntry& e = table6_[idx56];
        if (e.key == k) {
            best_m = e.best_move;
            lo     = static_cast<int>(e.lo);
            hi     = static_cast<int>(e.hi);
            return true;
        }
        return false;
    }

    __attribute__((always_inline))
    inline void store6(uint64_t key, int lo, int hi, uint8_t best_m) noexcept {
        const uint64_t k = normalize_key(key);
        const size_t idx56 = static_cast<size_t>((k >> 1) & mask56_);
        const int8_t lo8 = static_cast<int8_t>(std::clamp(lo, -65, 65));
        const int8_t hi8 = static_cast<int8_t>(std::clamp(hi, -65, 65));
        LocalTTEntry& e = table6_[idx56];
        if (e.key == k) {
            int8_t nlo = std::max(e.lo, lo8);
            int8_t nhi = std::min(e.hi, hi8);
            if (nlo > nhi) { nlo = lo8; nhi = hi8; }
            e.lo = nlo;
            e.hi = nhi;
            if (best_m < 64) {
                if (e.best_move >= 64) {
                    e.best_move = best_m;
                } else if (lo > -65 && best_m != e.best_move) {
                    e.second_move = e.best_move;
                    e.best_move   = best_m;
                }
            }
        } else {
            e.key         = k;
            e.lo          = lo8;
            e.hi          = hi8;
            e.best_move   = (best_m < 64) ? best_m : MOVE_NONE;
            e.second_move = MOVE_NONE;
        }
    }

    __attribute__((always_inline))
    inline bool probe_7_10(uint64_t key, int empties, int& lo, int& hi, uint8_t& best_m, uint8_t& sec_m) const noexcept {
        const uint64_t k = normalize_key(key);
        if (empties == 7) {
            const size_t idx7 = static_cast<size_t>((k >> 1) & mask7_);
            const LocalTTEntry& e = table7_[idx7];
            if (e.key == k) {
                best_m = e.best_move;
                sec_m  = e.second_move;
                lo     = static_cast<int>(e.lo);
                hi     = static_cast<int>(e.hi);
                return true;
            }
            return false;
        }
        const LocalTTBucket& b = (empties == 10)
            ? table10_[static_cast<size_t>((k >> 1) & mask10_)]
            : table810_[empties - 8][static_cast<size_t>((k >> 1) & mask810_)];
        const bool hit0 = (b.way[0].key == k);
        const bool hit1 = (b.way[1].key == k);
        if (!(hit0 | hit1)) return false;
        const LocalTTEntry& e = hit0 ? b.way[0] : b.way[1];
        best_m = e.best_move;
        sec_m  = e.second_move;
        lo     = static_cast<int>(e.lo);
        hi     = static_cast<int>(e.hi);
        return true;
    }

    inline void store_7_10(uint64_t key, int empties, int lo, int hi, uint8_t best_m) noexcept {
        const uint64_t k = normalize_key(key);
        const int8_t lo8 = static_cast<int8_t>(std::clamp(lo, -65, 65));
        const int8_t hi8 = static_cast<int8_t>(std::clamp(hi, -65, 65));

        auto merge_entry = [&](LocalTTEntry& e) noexcept {
            int8_t nlo = std::max(e.lo, lo8);
            int8_t nhi = std::min(e.hi, hi8);
            if (nlo > nhi) { nlo = lo8; nhi = hi8; }
            e.lo = nlo;
            e.hi = nhi;
            if (best_m < 64) {
                if (e.best_move >= 64) {
                    e.best_move = best_m;
                } else if (lo > -65 && best_m != e.best_move) {
                    e.second_move = e.best_move;
                    e.best_move   = best_m;
                }
            }
        };

        if (empties == 7) {
            const size_t idx7 = static_cast<size_t>((k >> 1) & mask7_);
            LocalTTEntry& e = table7_[idx7];
            if (e.key == k) {
                merge_entry(e);
            } else {
                e.key         = k;
                e.lo          = lo8;
                e.hi          = hi8;
                e.best_move   = (best_m < 64) ? best_m : MOVE_NONE;
                e.second_move = MOVE_NONE;
            }
            return;
        }
        LocalTTBucket& b = (empties == 10)
            ? table10_[static_cast<size_t>((k >> 1) & mask10_)]
            : table810_[empties - 8][static_cast<size_t>((k >> 1) & mask810_)];
        if (b.way[0].key == k) { merge_entry(b.way[0]); return; }
        if (b.way[1].key == k) { merge_entry(b.way[1]); return; }

        LocalTTEntry* dst = nullptr;
        if (b.way[0].key == 0ULL) {
            dst = &b.way[0];
        } else if (b.way[1].key == 0ULL) {
            dst = &b.way[1];
        } else {
            const bool exact0 = (b.way[0].lo > -65 && b.way[0].lo == b.way[0].hi);
            const bool exact1 = (b.way[1].lo > -65 && b.way[1].lo == b.way[1].hi);
            if (exact0 && !exact1) {
                dst = &b.way[1];
            } else if (!exact0 && exact1) {
                dst = &b.way[0];
            } else {
                b.way[1] = b.way[0];
                dst = &b.way[0];
            }
        }
        dst->key         = k;
        dst->lo          = lo8;
        dst->hi          = hi8;
        dst->best_move   = (best_m < 64) ? best_m : MOVE_NONE;
        dst->second_move = MOVE_NONE;
    }

    bool probe56(uint64_t key, int empties, int& lo, int& hi, uint8_t& best_m) const noexcept {
        if (empties != 5 && empties != 6) {
            return (empties >= 7) ? probe(key, empties, lo, hi, best_m) : false;
        }
        const uint64_t k = normalize_key(key);
        const size_t idx56 = static_cast<size_t>((k >> 1) & ((empties == 5) ? (kBuckets5 - 1u) : mask56_));
        const LocalTTEntry& e = (empties == 5) ? table5_[idx56] : table6_[idx56];
        if (e.key == k) {
            best_m = e.best_move;
            lo     = static_cast<int>(e.lo);
            hi     = static_cast<int>(e.hi);
            return true;
        }
        return false;
    }

    void store56(uint64_t key, int empties, int lo, int hi, uint8_t best_m) noexcept {
        if (empties != 5 && empties != 6) {
            if (empties >= 7) store(key, empties, lo, hi, best_m);
            return;
        }
        const uint64_t k = normalize_key(key);
        const size_t idx56 = static_cast<size_t>((k >> 1) & ((empties == 5) ? (kBuckets5 - 1u) : mask56_));
        const int8_t lo8 = static_cast<int8_t>(std::clamp(lo, -65, 65));
        const int8_t hi8 = static_cast<int8_t>(std::clamp(hi, -65, 65));
        LocalTTEntry& e = (empties == 5) ? table5_[idx56] : table6_[idx56];
        if (e.key == k) {
            int8_t nlo = std::max(e.lo, lo8);
            int8_t nhi = std::min(e.hi, hi8);
            if (nlo > nhi) { nlo = lo8; nhi = hi8; }
            e.lo = nlo;
            e.hi = nhi;
            if (best_m < 64) {
                if (e.best_move >= 64) {
                    e.best_move = best_m;
                } else if (lo > -65 && best_m != e.best_move) {
                    e.second_move = e.best_move;
                    e.best_move   = best_m;
                }
            }
        } else {
            e.key         = k;
            e.lo          = lo8;
            e.hi          = hi8;
            e.best_move   = (best_m < 64) ? best_m : MOVE_NONE;
            e.second_move = MOVE_NONE;
        }
    }

    // Exact endgame bounds are mathematically invariant across moves (compat no-op).
    void new_search() noexcept {}

    void prefetch(uint64_t key, int empties = 7) const noexcept {
        const uint64_t k = normalize_key(key);
        if (empties == 5) {
            __builtin_prefetch(&table5_[static_cast<size_t>((k >> 1) & (kBuckets5 - 1u))], 0, 3);
        } else if (empties == 6) {
            __builtin_prefetch(&table6_[static_cast<size_t>((k >> 1) & mask56_)], 0, 3);
        } else if (empties == 7) {
            __builtin_prefetch(&table7_[static_cast<size_t>((k >> 1) & mask7_)], 0, 3);
        } else if (empties == 10) {
            __builtin_prefetch(&table10_[static_cast<size_t>((k >> 1) & mask10_)], 0, 3);
        } else if (empties >= 8 && empties <= (7 + kTiers810)) {
            __builtin_prefetch(&table810_[empties - 8][static_cast<size_t>((k >> 1) & mask810_)], 0, 3);
        }
    }

    bool probe(uint64_t key, int empties, int& lo, int& hi, uint8_t& best_m) const noexcept {
        uint8_t dummy_sec = MOVE_NONE;
        return probe(key, empties, lo, hi, best_m, dummy_sec);
    }

    bool probe(uint64_t key, int empties, int& lo, int& hi, uint8_t& best_m, uint8_t& sec_m) const noexcept {
        if (empties == 5 || empties == 6) {
            sec_m = MOVE_NONE;
            return probe56(key, empties, lo, hi, best_m);
        }
        const uint64_t k = normalize_key(key);
        if (empties == 7) {
            const size_t idx7 = static_cast<size_t>((k >> 1) & mask7_);
            const LocalTTEntry& e = table7_[idx7];
            if (e.key == k) {
                best_m = e.best_move;
                sec_m  = e.second_move;
                lo     = static_cast<int>(e.lo);
                hi     = static_cast<int>(e.hi);
                return true;
            }
            return false;
        }
        if (empties >= 8 && empties <= 10) {
            const LocalTTBucket& b = (empties == 10) ? table10_[static_cast<size_t>((k >> 1) & mask10_)] : table810_[empties - 8][static_cast<size_t>((k >> 1) & mask810_)];
            const bool hit0 = (b.way[0].key == k);
            const bool hit1 = (b.way[1].key == k);
            if (!(hit0 | hit1)) return false;
            const LocalTTEntry& e = hit0 ? b.way[0] : b.way[1];
            best_m = e.best_move;
            sec_m  = e.second_move;
            lo     = static_cast<int>(e.lo);
            hi     = static_cast<int>(e.hi);
            return true;
        }
        return false;
    }

    void store(uint64_t key, int empties, int lo, int hi, uint8_t best_m) noexcept {
        if (empties == 5 || empties == 6) {
            store56(key, empties, lo, hi, best_m);
            return;
        }
        const uint64_t k = normalize_key(key);
        const int8_t lo8 = static_cast<int8_t>(std::clamp(lo, -65, 65));
        const int8_t hi8 = static_cast<int8_t>(std::clamp(hi, -65, 65));

        auto merge_entry = [&](LocalTTEntry& e) noexcept {
            int8_t nlo = std::max(e.lo, lo8);
            int8_t nhi = std::min(e.hi, hi8);
            if (nlo > nhi) { nlo = lo8; nhi = hi8; }
            e.lo = nlo;
            e.hi = nhi;
            if (best_m < 64) {
                if (e.best_move >= 64) {
                    e.best_move = best_m;
                } else if (lo > -65 && best_m != e.best_move) {
                    e.second_move = e.best_move;
                    e.best_move   = best_m;
                }
            }
        };

        if (empties == 7) {
            const size_t idx7 = static_cast<size_t>((k >> 1) & mask7_);
            LocalTTEntry& e = table7_[idx7];
            if (e.key == k) {
                merge_entry(e);
            } else {
                e.key         = k;
                e.lo          = lo8;
                e.hi          = hi8;
                e.best_move   = (best_m < 64) ? best_m : MOVE_NONE;
                e.second_move = MOVE_NONE;
            }
            return;
        }
        if (empties >= 8 && empties <= 10) {
            LocalTTBucket& b = (empties == 10) ? table10_[static_cast<size_t>((k >> 1) & mask10_)] : table810_[empties - 8][static_cast<size_t>((k >> 1) & mask810_)];
            if (b.way[0].key == k) { merge_entry(b.way[0]); return; }
            if (b.way[1].key == k) { merge_entry(b.way[1]); return; }

            LocalTTEntry* dst = nullptr;
            if (b.way[0].key == 0ULL) {
                dst = &b.way[0];
            } else if (b.way[1].key == 0ULL) {
                dst = &b.way[1];
            } else {
                const bool exact0 = (b.way[0].lo > -65 && b.way[0].lo == b.way[0].hi);
                const bool exact1 = (b.way[1].lo > -65 && b.way[1].lo == b.way[1].hi);
                if (exact0 && !exact1) {
                    dst = &b.way[1];
                } else if (!exact0 && exact1) {
                    dst = &b.way[0];
                } else {
                    b.way[1] = b.way[0];
                    dst = &b.way[0];
                }
            }

            dst->key         = k;
            dst->lo          = lo8;
            dst->hi          = hi8;
            dst->best_move   = (best_m < 64) ? best_m : MOVE_NONE;
            dst->second_move = MOVE_NONE;
        }
    }

private:
    bool   compact_mode_ = false;
    size_t mask56_       = kMask56;
    size_t mask7_        = kMask7;
    size_t mask810_      = kMask810;
    size_t mask10_       = kMask10;
    std::array<LocalTTEntry, kBuckets5> table5_{};
    std::array<LocalTTEntry, kBuckets56> table6_{};
    std::array<LocalTTEntry, kBuckets7>  table7_{};
    std::array<std::array<LocalTTBucket, kBuckets810>, kTiers810> table810_{};
    std::array<LocalTTBucket, kBuckets10> table10_{};
    alignas(64) uint8_t killers_[32][2]{};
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

// Phase E16-A: Register-packed shallow solver for empties == 5..6 (<bool IsNWS> specialized):
inline constexpr std::array<uint64_t, 16> PARITY_QUAD_MASK = PARITY_MASK;

#if P2C_SHALLOW_BITMASK_PARITY
__attribute__((noinline, cold))
inline int solve_shallow_5_nws_after_pass(uint64_t P, uint64_t O, int alpha,
                                          uint8_t parity, uint64_t& nodes,
                                          uint64_t pre_moves) noexcept {
    ++nodes;
    int stab_score = 0;
    if (eg_stability_cutoff_nws(P, O, alpha, 5, stab_score)) {
        return stab_score;
    }
    const bb::FastFlipContext fctx(P, O);
    const uint64_t emp = ~(P | O);
    const uint64_t lone_m = bb::lone_empties_gpr(emp) & pre_moves;
    const uint64_t odd_m  = (pre_moves & PARITY_QUAD_MASK[parity & 15u]) & ~lone_m;
    const uint64_t even_m = pre_moves & ~(lone_m | odd_m);
    const uint64_t tiers[3] = {lone_m, odd_m, even_m};
    int best = -65;
    for (int t = 0; t < 3; ++t) {
        uint64_t tm = tiers[t];
        while (tm) {
            const int sq = bb::ctz(tm);
            tm &= (tm - 1ULL);
            const uint64_t fl = fctx.calc_flip_unchecked(sq);
            const uint64_t cP = O ^ fl;
            int sc;
            if (cP == 0ULL) {
                sc = 64;
            } else {
                const uint64_t cO = P ^ fl ^ (1ULL << sq);
                const uint8_t c_par = static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]);
                uint64_t rem4 = emp ^ (1ULL << sq);
                const uint32_t s0 = static_cast<uint32_t>(bb::ctz(rem4)); rem4 &= (rem4 - 1ULL);
                const uint32_t s1 = static_cast<uint32_t>(bb::ctz(rem4)); rem4 &= (rem4 - 1ULL);
                const uint32_t s2 = static_cast<uint32_t>(bb::ctz(rem4)); rem4 &= (rem4 - 1ULL);
                const uint32_t s3 = static_cast<uint32_t>(bb::ctz(rem4));
                const uint64_t sq_par = static_cast<uint64_t>(s0 | (s1 << 8) | (s2 << 16) | (s3 << 24))
                                      | (static_cast<uint64_t>(c_par) << 32);
                sc = last4_nws_packed(cP, cO, alpha, sq_par, nodes);
            }
            if (sc > best) {
                best = sc;
                if (best > alpha) return best;
            }
        }
    }
    return (best > -65) ? best : final_disc_diff(P, O);
}

// 5-register hot path for 5e NWS (passed=false, pre_moves=~0ULL, no LocalTT when kUseLocalTT5NWS==0).
__attribute__((noinline))
inline int solve_shallow_5_nws(uint64_t P, uint64_t O, int alpha,
                               uint8_t parity, uint64_t& nodes) noexcept {
    ++nodes;
    {
        const int stab_score = eg_stability_cutoff_nws_val(P, O, alpha, 5);
        if (stab_score != kNoStabCutoff) {
            return stab_score;
        }
    }

    const bb::FastFlipContext fctx(P, O);
    const uint64_t emp = ~(P | O);
    const uint64_t lone_m = bb::lone_empties_gpr(emp);
    const uint64_t odd_all = emp & PARITY_QUAD_MASK[parity & 15u];

    int best = -65;
    auto run_tier5 = [&](uint64_t tm) __attribute__((always_inline)) -> bool {
        while (tm) {
            const int sq = bb::ctz(tm);
            tm &= (tm - 1ULL);
            if ((O & FLIP_NEIGHBOR_MASK[sq]) == 0ULL) continue;
            const uint64_t fl = fctx.calc_flip_unchecked(sq);
            if (fl == 0ULL) continue;
            const uint64_t cP = O ^ fl;
            int sc;
            if (cP == 0ULL) {
                sc = 64;
            } else {
                const uint64_t cO    = P ^ fl ^ (1ULL << sq);
                const uint8_t  c_par = static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]);
                uint64_t rem4 = emp ^ (1ULL << sq);
                const uint32_t s0 = static_cast<uint32_t>(bb::ctz(rem4)); rem4 &= (rem4 - 1ULL);
                const uint32_t s1 = static_cast<uint32_t>(bb::ctz(rem4)); rem4 &= (rem4 - 1ULL);
                const uint32_t s2 = static_cast<uint32_t>(bb::ctz(rem4)); rem4 &= (rem4 - 1ULL);
                const uint32_t s3 = static_cast<uint32_t>(bb::ctz(rem4));
                const uint64_t sq_par = static_cast<uint64_t>(s0 | (s1 << 8) | (s2 << 16) | (s3 << 24))
                                      | (static_cast<uint64_t>(c_par) << 32);
                sc = last4_nws_packed(cP, cO, alpha, sq_par, nodes);
            }
            if (sc > best) {
                best = sc;
                if (best > alpha) return true;
            }
        }
        return false;
    };
    if (run_tier5(lone_m)) return best;
    if (run_tier5(odd_all & ~lone_m)) return best;
    if (run_tier5(emp & ~(lone_m | odd_all))) return best;

    if (__builtin_expect(best > -65, 1)) {
        return best;
    }
    const uint64_t opp_moves = bb::get_moves(O, P);
    if (opp_moves == 0ULL) {
        return final_disc_diff(P, O);
    }
    return -solve_shallow_5_nws_after_pass(O, P, -alpha - 1, parity, nodes, opp_moves);
}

__attribute__((noinline, cold))
inline int solve_shallow_6_nws_after_pass(uint64_t P, uint64_t O, int alpha,
                                          uint8_t parity, uint64_t& nodes,
                                          uint64_t pre_moves) noexcept {
    ++nodes;
    {
        const int stab_score = eg_stability_cutoff_nws_val(P, O, alpha, 6);
        if (stab_score != kNoStabCutoff) {
            return stab_score;
        }
    }
    if (pre_moves != ~0ULL && (pre_moves & (pre_moves - 1)) == 0ULL) {
        const int sq = bb::ctz(pre_moves);
        const uint64_t fl = bb::FastFlipContext(P, O).calc_flip_unchecked(sq);
        const uint64_t cP = O ^ fl;
        if (cP == 0ULL) return 64;
        const uint64_t cO = P ^ fl ^ (1ULL << sq);
        const uint8_t c_par = static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]);
        return -solve_shallow_5_nws(cP, cO, -alpha - 1, c_par, nodes);
    }
    const bb::FastFlipContext fctx(P, O);
    const uint64_t emp = ~(P | O);
    const uint64_t lone_m = bb::lone_empties_gpr(emp) & pre_moves;
    const uint64_t odd_m  = (pre_moves & PARITY_QUAD_MASK[parity & 15u]) & ~lone_m;
    const uint64_t even_m = pre_moves & ~(lone_m | odd_m);
    const uint64_t tiers[3] = {lone_m, odd_m, even_m};
    int best = -65;
    for (int t = 0; t < 3; ++t) {
        uint64_t tm = tiers[t];
        while (tm) {
            const int sq = bb::ctz(tm);
            tm &= (tm - 1ULL);
            const uint64_t fl = fctx.calc_flip_unchecked(sq);
            const uint64_t cP = O ^ fl;
            int sc;
            if (cP == 0ULL) {
                sc = 64;
            } else {
                const uint64_t cO = P ^ fl ^ (1ULL << sq);
                const uint8_t c_par = static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]);
                sc = -solve_shallow_5_nws(cP, cO, -alpha - 1, c_par, nodes);
            }
            if (sc > best) {
                best = sc;
                if (best > alpha) return best;
            }
        }
    }
    return (best > -65) ? best : final_disc_diff(P, O);
}

// 8-register hot path for 6e NWS (zero stack arguments).
__attribute__((noinline))
inline int solve_shallow_6_nws(uint64_t P, uint64_t O, int alpha,
                               uint8_t parity, uint64_t& nodes,
                               uint64_t pre_moves, LocalEndgameTT* local_tt,
                               uint64_t pre_key) noexcept {
    if (__builtin_expect(pre_moves == 0ULL, 0)) {
        ++nodes;
        const uint64_t opp_moves = bb::get_moves(O, P);
        if (opp_moves == 0ULL) return final_disc_diff(P, O);
        return -solve_shallow_6_nws_after_pass(O, P, -alpha - 1, parity, nodes, opp_moves);
    }

    ++nodes;
    {
        const int stab_score = eg_stability_cutoff_nws_val(P, O, alpha, 6);
        if (stab_score != kNoStabCutoff) {
            return stab_score;
        }
    }
    const bool use_ltt = (local_tt != nullptr);
    uint64_t key = 0ULL;
    uint8_t tt_m1 = MOVE_NONE;
    if (use_ltt) {
        key = (pre_key != 0ULL) ? pre_key : hash_board(P, O);
        int l_lo = -65, l_hi = 65;
        if (local_tt->probe6(key, l_lo, l_hi, tt_m1)) {
            if (l_lo > -65 && l_lo > alpha) return l_lo;
            if (l_hi < 65  && l_hi <= alpha) return l_hi;
            if (l_lo > -65 && l_hi < 65 && l_lo == l_hi) return l_lo;
        }
    }

    const bool lazy = (pre_moves == ~0ULL);
    const bb::FastFlipContext fctx(P, O);
    const uint64_t emp = ~(P | O);

    int best = -65;
    uint8_t best_sq = MOVE_NONE;
    int legal_cnt = lazy ? 0 : 2;
    bool cutoff = false;

    auto eval_sq = [&](int sq) __attribute__((always_inline)) -> bool {
        if (lazy && (O & FLIP_NEIGHBOR_MASK[sq]) == 0ULL) return false;
        const uint64_t fl = fctx.calc_flip_unchecked(sq);
        if (lazy) {
            if (fl == 0ULL) return false;
            ++legal_cnt;
        }
        const uint64_t cP = O ^ fl;
        int sc;
        if (cP == 0ULL) {
            sc = 64;
        } else {
            const uint64_t cO    = P ^ fl ^ (1ULL << sq);
            const uint8_t  c_par = static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]);
            sc = -solve_shallow_5_nws(cP, cO, -alpha - 1, c_par, nodes);
        }
        if (sc > best) {
            best = sc;
            best_sq = static_cast<uint8_t>(sq);
            if (best > alpha) return true;
        }
        return false;
    };

    uint8_t tt_tried_sq = MOVE_NONE;
    if (tt_m1 < 64 && (((lazy ? emp : pre_moves) >> tt_m1) & 1ULL) != 0ULL) {
        tt_tried_sq = tt_m1;
        cutoff = eval_sq(tt_m1);
    }

    if (!cutoff) {
        const uint64_t cand_emp = (lazy ? emp : pre_moves)
            & ((tt_tried_sq < 64) ? ~(1ULL << tt_tried_sq) : ~0ULL);
        const uint64_t lone_m  = bb::lone_empties_gpr(emp) & cand_emp;
        const uint64_t odd_all = cand_emp & PARITY_QUAD_MASK[parity & 15u];
        auto run_tier6 = [&](uint64_t tm) __attribute__((always_inline)) -> bool {
            while (tm) {
                const int sq = bb::ctz(tm);
                tm &= (tm - 1ULL);
                if (eval_sq(sq)) return true;
            }
            return false;
        };
        cutoff = run_tier6(lone_m)
              || run_tier6(odd_all & ~lone_m)
              || run_tier6(cand_emp & ~(lone_m | odd_all));
    }

    if (__builtin_expect(best > -65, 1)) {
        if (use_ltt && (cutoff || legal_cnt >= 2)) {
            local_tt->store6(key, (best > alpha) ? best : -65, (best <= alpha) ? best : 65, best_sq);
        }
        return best;
    }
    const uint64_t opp_moves = bb::get_moves(O, P);
    if (opp_moves == 0ULL) {
        return final_disc_diff(P, O);
    }
    return -solve_shallow_6_nws_after_pass(O, P, -alpha - 1, parity, nodes, opp_moves);
}
#endif // P2C_SHALLOW_BITMASK_PARITY

template <bool IsNWS, int Empties>
inline int solve_shallow_5_6_packed(uint64_t P, uint64_t O, int alpha, int beta,
                                    uint8_t parity,
                                    uint64_t el64, uint32_t qcnt16,
                                    bool passed, uint64_t& nodes,
                                    uint64_t pre_moves = ~0ULL,
                                    LocalEndgameTT* local_tt = nullptr,
                                    uint64_t pre_key = 0ULL) noexcept {
    static_assert(Empties == 5 || Empties == 6, "Empties must be 5 or 6");
#if P2C_SHALLOW_BITMASK_PARITY
    if constexpr (IsNWS && !kUseLocalTT5NWS) {
        (void)beta; (void)el64; (void)qcnt16;
        if constexpr (Empties == 5) {
            return passed
                ? solve_shallow_5_nws_after_pass(P, O, alpha, parity, nodes, pre_moves)
                : solve_shallow_5_nws(P, O, alpha, parity, nodes);
        } else {
            return passed
                ? solve_shallow_6_nws_after_pass(P, O, alpha, parity, nodes, pre_moves)
                : solve_shallow_6_nws(P, O, alpha, parity, nodes, pre_moves, local_tt, pre_key);
        }
    }
#endif
    ++nodes;
    [[maybe_unused]] const bool allow_ltt5 = kUseLocalTT5NWS && (local_tt == nullptr || !local_tt->is_compact());
    [[maybe_unused]] bool use_ltt = false;
    [[maybe_unused]] uint64_t key = 0ULL;
    [[maybe_unused]] uint8_t tt_m1 = MOVE_NONE;
    if constexpr (Empties >= kLocalTTMinEmpties && (Empties == 6 || !IsNWS || kUseLocalTT5NWS)) {
        use_ltt = (local_tt != nullptr) && !passed && (Empties == 6 || !IsNWS || allow_ltt5);
        if (use_ltt) {
            key = (pre_key != 0ULL) ? pre_key : hash_board(P, O);
            int l_lo = -65, l_hi = 65;
            if (local_tt->probe56(key, Empties, l_lo, l_hi, tt_m1)) {
                if (l_lo > -65 && l_lo >= beta) return l_lo;
                if (l_hi < 65  && l_hi <= alpha) return l_hi;
                if (l_lo > -65 && l_hi < 65 && l_lo == l_hi) return l_lo;
                if constexpr (!IsNWS) {
                    if (l_lo > alpha) alpha = l_lo;
                    if (l_hi < beta)  beta  = l_hi;
                    if (alpha >= beta) return (l_lo > -65) ? l_lo : l_hi;
                }
            }
        }
    } else {
        (void)pre_key;
    }

    int stab_score = 0;
    if constexpr (IsNWS) {
        if (eg_stability_cutoff_nws(P, O, alpha, Empties, stab_score)) {
            return stab_score;
        }
    } else {
        if (stability_cutoff(P, O, alpha, beta, Empties, stab_score)) {
            return stab_score;
        }
    }

    [[maybe_unused]] const int a0 = alpha;
    [[maybe_unused]] const int b0 = beta;
    const bool lazy = (pre_moves == ~0ULL);
    const bb::FastFlipContext fctx(P, O);

    int best = -65;
    uint8_t best_sq = MOVE_NONE;
    int legal_cnt = 0;
    bool cutoff = false;

#if P2C_SHALLOW_BITMASK_PARITY
    (void)el64;
    (void)qcnt16;
    const uint64_t emp = ~(P | O);
    auto eval_sq = [&](int sq) __attribute__((always_inline)) -> bool {
        if (lazy && (O & FLIP_NEIGHBOR_MASK[sq]) == 0ULL) return false;
        const uint64_t fl = fctx.calc_flip_unchecked(sq);
        if (lazy && fl == 0ULL) return false;
        ++legal_cnt;
        const uint64_t cP = O ^ fl;
        int sc;
        if (cP == 0ULL) {
            sc = 64;
        } else {
            const uint64_t cO    = P ^ fl ^ (1ULL << sq);
            const uint8_t  c_par = static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]);
            if constexpr (Empties == 5) {
                uint64_t rem4 = emp ^ (1ULL << sq);
                const int s0 = bb::ctz(rem4); rem4 &= (rem4 - 1ULL);
                const int s1 = bb::ctz(rem4); rem4 &= (rem4 - 1ULL);
                const int s2 = bb::ctz(rem4); rem4 &= (rem4 - 1ULL);
                const int s3 = bb::ctz(rem4);
                if constexpr (IsNWS) {
                    sc = last4_nws(cP, cO, alpha, s0, s1, s2, s3, c_par, nodes, 0u);
                } else {
                    sc = last4_min(cP, cO, alpha, beta, s0, s1, s2, s3, c_par, false, nodes);
                }
            } else {
                uint64_t child_key = 0ULL;
                if constexpr (5 >= kLocalTTMinEmpties && kUseLocalTT5NWS) {
                    if (local_tt != nullptr && (!IsNWS || allow_ltt5)) {
                        child_key = hash_board(cP, cO);
                        local_tt->prefetch(child_key, 5);
                    }
                }
                if constexpr (IsNWS) {
                    sc = -solve_shallow_5_6_packed<true, 5>(cP, cO, -alpha - 1, -alpha, c_par,
                                                            0ULL, 0u, false, nodes, ~0ULL,
                                                            local_tt, child_key);
                } else {
                    sc = -solve_shallow_5_6_packed<false, 5>(cP, cO, -beta, -alpha, c_par,
                                                             0ULL, 0u, false, nodes, ~0ULL,
                                                             local_tt, child_key);
                }
            }
        }
        if (sc > best) {
            best = sc;
            best_sq = static_cast<uint8_t>(sq);
            if constexpr (IsNWS) {
                if (best > alpha) return true;
            } else {
                if (best > alpha) {
                    alpha = best;
                    if (alpha >= beta) return true;
                }
            }
        }
        return false;
    };

    uint8_t tt_tried_sq = MOVE_NONE;
    if constexpr (Empties >= kLocalTTMinEmpties && (Empties == 6 || !IsNWS || kUseLocalTT5NWS)) {
        if (tt_m1 < 64 && (((lazy ? emp : pre_moves) >> tt_m1) & 1ULL) != 0ULL) {
            tt_tried_sq = tt_m1;
            cutoff = eval_sq(tt_m1);
        }
    }

    if (!cutoff) {
        const uint64_t cand_emp = (lazy ? emp : pre_moves)
            & ((tt_tried_sq < 64) ? ~(1ULL << tt_tried_sq) : ~0ULL);
        const uint64_t lone_m = bb::lone_empties_gpr(emp) & cand_emp;
        const uint64_t odd_m  = (cand_emp & PARITY_QUAD_MASK[parity & 15u]) & ~lone_m;
        const uint64_t even_m = cand_emp & ~(lone_m | odd_m);

        uint64_t tm = lone_m, t1 = odd_m, t2 = even_m;
        for (int t = 0; t < 3 && !cutoff; ++t) {
            while (tm) {
                const int sq = bb::ctz(tm);
                tm &= (tm - 1ULL);
                if (eval_sq(sq)) {
                    cutoff = true;
                    break;
                }
            }
            tm = t1;
            t1 = t2;
        }
    }
#else
    auto eval_idx = [&](int idx) -> bool {
        const int sq = static_cast<int>((el64 >> (idx << 3)) & 0xFFULL);
        if (!lazy && !((pre_moves >> sq) & 1ULL)) return false;
        if (lazy && (O & FLIP_NEIGHBOR_MASK[sq]) == 0ULL) return false;
        const uint64_t fl = fctx.calc_flip_unchecked(sq);
        if (lazy && fl == 0ULL) return false;
        ++legal_cnt;
        const uint64_t cP = O ^ fl;
        int sc;
        if (cP == 0ULL) {
            sc = 64;
        } else {
            const uint64_t cO       = P ^ fl ^ (1ULL << sq);
            const uint8_t  c_par    = static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]);
            const uint64_t child_el = remove_empty_64(el64, idx);
            if constexpr (Empties == 5) {
                const int s0 = static_cast<int>(child_el & 0xFFULL);
                const int s1 = static_cast<int>((child_el >> 8) & 0xFFULL);
                const int s2 = static_cast<int>((child_el >> 16) & 0xFFULL);
                const int s3 = static_cast<int>((child_el >> 24) & 0xFFULL);
                if constexpr (IsNWS) {
                    sc = last4_nws(cP, cO, alpha, s0, s1, s2, s3, c_par, nodes, 0u);
                } else {
                    sc = last4_min(cP, cO, alpha, beta, s0, s1, s2, s3, c_par, false, nodes);
                }
            } else {
                const uint32_t child_qc = qcnt16 - QUADRANT_DEC[sq];
                uint64_t child_key = 0ULL;
                if constexpr (5 >= kLocalTTMinEmpties && kUseLocalTT5NWS) {
                    if (local_tt != nullptr && (!IsNWS || allow_ltt5)) {
                        child_key = hash_board(cP, cO);
                        local_tt->prefetch(child_key, 5);
                    }
                }
                if constexpr (IsNWS) {
                    sc = -solve_shallow_5_6_packed<true, 5>(cP, cO, -alpha - 1, -alpha, c_par,
                                                            child_el, child_qc, false, nodes, ~0ULL,
                                                            local_tt, child_key);
                } else {
                    sc = -solve_shallow_5_6_packed<false, 5>(cP, cO, -beta, -alpha, c_par,
                                                             child_el, child_qc, false, nodes, ~0ULL,
                                                             local_tt, child_key);
                }
            }
        }
        if (sc > best) {
            best = sc;
            best_sq = static_cast<uint8_t>(sq);
            if constexpr (IsNWS) {
                if (best > alpha) return true;
            } else {
                if (best > alpha) {
                    alpha = best;
                    if (alpha >= beta) return true;
                }
            }
        }
        return false;
    };

    [[maybe_unused]] int idx_tt = -1;
    if constexpr (Empties >= kLocalTTMinEmpties && (Empties == 6 || !IsNWS || kUseLocalTT5NWS)) {
        if (tt_m1 < 64 && (((~(P | O)) >> tt_m1) & 1ULL) != 0ULL) {
            const int cand = find_empty_idx_64(el64, tt_m1);
            if (cand < Empties) {
                idx_tt = cand;
                cutoff = eval_idx(idx_tt);
            }
        }
    }

    if (!cutoff) {
        uint32_t odd_mask = 0u, lone_mask = 0u;
        decode_qcnt_masks(qcnt16, odd_mask, lone_mask);

        uint32_t lone_m = 0u, odd_m = 0u, even_m = 0u;
        {
            uint64_t scan = el64;
            for (int i = 0; i < Empties; ++i) {
                const int sq = static_cast<int>(scan & 0xFFULL);
                scan >>= 8;
                const uint32_t qbit = QUADRANT_BIT[sq];
                const uint32_t ibit = 1u << i;
                if (lone_mask & qbit)     lone_m |= ibit;
                else if (odd_mask & qbit) odd_m  |= ibit;
                else                      even_m |= ibit;
            }
        }

        const uint32_t tiers[3] = {lone_m, odd_m, even_m};
        for (int t = 0; t < 3 && !cutoff; ++t) {
            uint32_t tm = tiers[t];
            while (tm) {
                const int idx = bb::ctz(static_cast<uint64_t>(tm));
                tm &= (tm - 1u);
                if constexpr (Empties >= kLocalTTMinEmpties && (Empties == 6 || !IsNWS || kUseLocalTT5NWS)) {
                    if (idx == idx_tt) continue;
                }
                if (eval_idx(idx)) {
                    cutoff = true;
                    break;
                }
            }
        }
    }
#endif

    if (best > -65) {
        if constexpr (Empties >= kLocalTTMinEmpties) {
            if (use_ltt && (cutoff || legal_cnt >= 2)) {
                local_tt->store56(key, Empties, (best > a0) ? best : -65, (best < b0) ? best : 65, best_sq);
            }
        }
        return best;
    }
    if (passed) {
        return final_disc_diff(P, O);
    }
    const uint64_t opp_moves = bb::get_moves(O, P);
    if (opp_moves == 0ULL) {
        return final_disc_diff(P, O);
    }
    if constexpr (IsNWS) {
        return -solve_shallow_5_6_packed<true, Empties>(O, P, -alpha - 1, -alpha, parity,
                                                        el64, qcnt16, true, nodes, opp_moves, local_tt, 0ULL);
    } else {
        return -solve_shallow_5_6_packed<false, Empties>(O, P, -beta, -alpha, parity,
                                                         el64, qcnt16, true, nodes, opp_moves, local_tt, 0ULL);
    }
}

inline int solve_shallow_5_6(uint64_t P, uint64_t O, int alpha, int beta,
                             uint8_t parity, int empties, uint64_t emp_mask,
                             bool passed, uint64_t& nodes,
                             uint64_t pre_moves = ~0ULL,
                             LocalEndgameTT* local_tt = nullptr) noexcept {
    uint64_t el64 = 0ULL;
    uint32_t qcnt16 = 0u;
#if !P2C_SHALLOW_BITMASK_PARITY
    build_empties_64(emp_mask, el64, qcnt16);
#else
    (void)emp_mask;
#endif
    if (beta == alpha + 1) {
        return (empties == 5)
            ? solve_shallow_5_6_packed<true, 5>(P, O, alpha, beta, parity,
                                                el64, qcnt16, passed, nodes, pre_moves, local_tt, 0ULL)
            : solve_shallow_5_6_packed<true, 6>(P, O, alpha, beta, parity,
                                                el64, qcnt16, passed, nodes, pre_moves, local_tt, 0ULL);
    }
    return (empties == 5)
        ? solve_shallow_5_6_packed<false, 5>(P, O, alpha, beta, parity,
                                             el64, qcnt16, passed, nodes, pre_moves, local_tt, 0ULL)
        : solve_shallow_5_6_packed<false, 6>(P, O, alpha, beta, parity,
                                             el64, qcnt16, passed, nodes, pre_moves, local_tt, 0ULL);
}

// Phase E16-A: Dedicated core-local solver for empties == 7..10 (<bool IsNWS> specialized):
// - Builds 64-bit el64 + 16-bit qcnt16 once at 8e and inherits through 7e -> 6e -> 5e -> 4e.
// - Compact Entry710 list[12] / ord[12] stack frame.
// - Lightweight 7e MO (skips pot_mob & c_stab; uses popcount_corners + O(1) qcnt16 parity).
// - Pass-1 child_key hashing + prefetch hiding (and reuses child_key in Pass 2).
#if P2C_SHALLOW_BITMASK_PARITY && P2C_FAST_LOCAL_MO
struct LocalSearchCtx {
    uint64_t nodes;
    const AbortGuard* abort;
    LocalEndgameTT* local_tt;
};

// 7-register NWS solver strictly for empties in [7..10], specialized for IsSeven (7e vs 8..10e).
template <bool IsSeven>
inline int solve_local_endgame_7_10_nws_spec(uint64_t P, uint64_t O, int alpha,
                                             uint32_t par_emp, LocalSearchCtx* ctx,
                                             uint64_t pre_moves, uint64_t pre_key) noexcept {
    const uint8_t parity = static_cast<uint8_t>(par_emp & 0xFFu);
    const int empties    = IsSeven ? 7 : static_cast<int>(par_emp >> 8);
    if constexpr (!IsSeven) {
        if (empties >= 9 && ctx->abort->check(ctx->nodes)) return SCORE_ABORT;
    }

    LocalEndgameTT* const local_tt = ctx->local_tt;
    if (pre_moves != ~0ULL && pre_moves != 0ULL && (pre_moves & (pre_moves - 1)) == 0ULL) {
        ++ctx->nodes;
        const int sq = bb::ctz(pre_moves);
        const uint64_t fl = bb::FastFlipContext(P, O).calc_flip_unchecked(sq);
        const uint64_t cP = O ^ fl;
        if (cP == 0ULL) return 64;
        const uint64_t cO = P ^ fl ^ (1ULL << sq);
        const uint8_t c_par = static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]);
        if constexpr (IsSeven) {
            uint64_t c_key6 = 0ULL;
            if constexpr (6 >= kLocalTTMinEmpties) {
                if (local_tt != nullptr) {
                    c_key6 = hash_board(cP, cO);
                    local_tt->prefetch(c_key6, 6);
                }
            }
            return -solve_shallow_6_nws(cP, cO, -alpha - 1, c_par, ctx->nodes, ~0ULL, local_tt, c_key6);
        } else if (empties == 8) {
            const uint32_t c_pe = static_cast<uint32_t>(c_par) | (7u << 8);
            return -solve_local_endgame_7_10_nws_spec<true>(cP, cO, -alpha - 1, c_pe, ctx, ~0ULL, 0ULL);
        } else {
            const uint32_t c_pe = static_cast<uint32_t>(c_par) | (static_cast<uint32_t>(empties - 1) << 8);
            const int sc = solve_local_endgame_7_10_nws_spec<false>(cP, cO, -alpha - 1, c_pe, ctx, ~0ULL, 0ULL);
            return (std::abs(sc) >= SCORE_ABORT) ? SCORE_ABORT : -sc;
        }
    }

    if (__builtin_expect(pre_moves == 0ULL, 0)) {
        ++ctx->nodes;
        const uint64_t opp_moves = bb::get_moves(O, P);
        if (opp_moves == 0ULL) {
            return final_disc_diff(P, O);
        }
        const int sc = solve_local_endgame_7_10_nws_spec<IsSeven>(O, P, -alpha - 1, par_emp, ctx, opp_moves, 0ULL);
        if constexpr (!IsSeven) {
            if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
        }
        return -sc;
    }

    ++ctx->nodes;
    const uint64_t key = (local_tt != nullptr) ? ((pre_key != 0ULL) ? pre_key : hash_board(P, O)) : 0ULL;
    if (local_tt != nullptr && pre_key == 0ULL) {
        local_tt->prefetch(key, empties);
    }

    {
        const int stab_score = eg_stability_cutoff_nws_val(P, O, alpha, empties);
        if (stab_score != kNoStabCutoff) {
            return stab_score;
        }
    }

    uint8_t tt_m1 = MOVE_NONE;
    uint8_t tt_m2 = MOVE_NONE;
    if (local_tt != nullptr) {
        int l_lo = -65, l_hi = 65;
        if (local_tt->probe_7_10(key, empties, l_lo, l_hi, tt_m1, tt_m2)) {
            if (l_lo > -65 && l_lo > alpha) return l_lo;
            if (l_hi < 65  && l_hi <= alpha) return l_hi;
            if (l_lo > -65 && l_hi < 65 && l_lo == l_hi) return l_lo;
        }
    }

    uint64_t moves = (pre_moves != ~0ULL) ? pre_moves : bb::get_moves(P, O);
    if (__builtin_expect(moves == 0ULL, 0)) {
        const uint64_t opp_moves = bb::get_moves(O, P);
        if (opp_moves == 0ULL) {
            return final_disc_diff(P, O);
        }
        const int sc = solve_local_endgame_7_10_nws_spec<IsSeven>(O, P, -alpha - 1, par_emp, ctx, opp_moves, 0ULL);
        if constexpr (!IsSeven) {
            if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
        }
        return -sc;
    }

    const bool is_forced = ((moves & (moves - 1)) == 0ULL);
    const int  child_emp = IsSeven ? 6 : (empties - 1);
    int best             = -65;
    uint8_t best_sq      = MOVE_NONE;
    [[maybe_unused]] bool aborted = false;

    auto try_child = [&](int sq, uint64_t cP, uint64_t cO, uint64_t c_moves, uint64_t c_key = 0ULL) __attribute__((always_inline)) -> bool {
        if (cP == 0ULL) {
            best = 64;
            best_sq = static_cast<uint8_t>(sq);
            return (64 > alpha);
        }
        const uint8_t c_par = static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]);
        int sc;
        if constexpr (IsSeven) {
            sc = -solve_shallow_6_nws(cP, cO, -alpha - 1, c_par, ctx->nodes, c_moves, local_tt, c_key);
        } else if (child_emp == 7) {
            const uint32_t c_pe = static_cast<uint32_t>(c_par) | (7u << 8);
            sc = -solve_local_endgame_7_10_nws_spec<true>(cP, cO, -alpha - 1, c_pe, ctx, c_moves, c_key);
        } else {
            const uint32_t c_pe = static_cast<uint32_t>(c_par) | (static_cast<uint32_t>(child_emp) << 8);
            sc = solve_local_endgame_7_10_nws_spec<false>(cP, cO, -alpha - 1, c_pe, ctx, c_moves, c_key);
            if (std::abs(sc) >= SCORE_ABORT) {
                aborted = true;
                return true;
            }
            sc = -sc;
        }
        if (sc > best) {
            best = sc;
            best_sq = static_cast<uint8_t>(sq);
            if (best > alpha) return true;
        }
        return false;
    };

    bool cutoff = false;
    if (tt_m1 < 64) {
        const bb::FastFlipContext fctx_tt(P, O);
        const uint8_t tt_mvs[2] = {tt_m1, tt_m2};
        for (int ti = 0; ti < 2 && !cutoff; ++ti) {
            const uint8_t tm = tt_mvs[ti];
            if (tm < 64 && ((moves >> tm) & 1ULL)) {
                moves &= ~(1ULL << tm);
                const uint64_t fl = fctx_tt.calc_flip_unchecked(tm);
                const uint64_t cP = O ^ fl;
                const uint64_t cO = P ^ fl ^ (1ULL << tm);
                uint64_t c_key = 0ULL;
                if (cP != 0ULL && child_emp >= kLocalTTMinEmpties && local_tt != nullptr) {
                    c_key = hash_board(cP, cO);
                    local_tt->prefetch(c_key, child_emp);
                }
                cutoff = try_child(tm, cP, cO, ~0ULL, c_key);
                if constexpr (!IsSeven) { if (aborted) return SCORE_ABORT; }
            }
        }
    }

    if (!cutoff && moves != 0ULL) {
        if ((moves & (moves - 1)) == 0ULL) {
            const int sq = bb::ctz(moves);
            const uint64_t fl = bb::FastFlipContext(P, O).calc_flip_unchecked(sq);
            (void)try_child(sq, O ^ fl, P ^ fl ^ (1ULL << sq), ~0ULL, 0ULL);
            if constexpr (!IsSeven) { if (aborted) return SCORE_ABORT; }
        } else {
            struct Entry710 {
                uint64_t cP;
                uint64_t cO;
                uint64_t opp_moves;
                int      key_score;
                uint8_t  sq;
            };
            static_assert(sizeof(Entry710) == 32, "Entry710 must be 32 bytes");
            constexpr int kMaxLocal = IsSeven ? 8 : 12;
            const uint64_t lone_q_bb = bb::lone_empties_gpr(~(P | O));
            Entry710 list[kMaxLocal];
            int n = 0;
            const bb::FastFlipContext fctx(P, O);
            uint64_t m = moves;
            while (m && !cutoff) {
                int imm_sq = -1;
                uint64_t imm_cP = 0ULL, imm_cO = 0ULL, imm_om = 0ULL;
                while (m) {
                    const int sq = bb::ctz(m);
                    m &= (m - 1);
                    const uint64_t fl = fctx.calc_flip_unchecked(sq);
                    const uint64_t cP = O ^ fl;
                    if (cP == 0ULL) {
                        if (64 > alpha) {
                            best = 64;
                            best_sq = static_cast<uint8_t>(sq);
                            cutoff = true;
                            break;
                        }
                        list[n++] = Entry710{0ULL, P ^ fl ^ (1ULL << sq), 0ULL, -(1 << 24), static_cast<uint8_t>(sq)};
                        continue;
                    }
                    const uint64_t cO = P ^ fl ^ (1ULL << sq);
                    const uint64_t opp_moves = bb::get_moves(cP, cO);
                    if ((opp_moves == 0ULL) || ((opp_moves & (opp_moves - 1)) == 0ULL && (opp_moves & kCornerMask) == 0ULL)) {
                        imm_sq = sq;
                        imm_cP = cP;
                        imm_cO = cO;
                        imm_om = opp_moves;
                        break;
                    }
                    const int opp_mob   = bb::popcount(opp_moves) + bb::popcount_corners(opp_moves);
                    const int par_bonus = ((lone_q_bb >> sq) & 1ULL) ? 384 : ((parity & QUADRANT_BIT[sq]) ? 192 : 0);
                    int key_score = opp_mob * 512 - par_bonus - EG_SQUARE_VALUE[sq] * 4;
                    if constexpr (!IsSeven) {
                        if (empties >= 9) {
                            key_score -= get_corner_stability(cO) * 128;
                        }
                    }
                    list[n++] = Entry710{cP, cO, opp_moves, key_score, static_cast<uint8_t>(sq)};
                }
                if (!cutoff && imm_sq >= 0) {
                    if (try_child(imm_sq, imm_cP, imm_cO, imm_om, 0ULL)) {
                        if constexpr (!IsSeven) { if (aborted) return SCORE_ABORT; }
                        cutoff = true;
                        break;
                    }
                }
            }

            if (!cutoff) {
                int32_t keys[12];
                for (int i = 0; i < n; ++i) {
                    keys[i] = static_cast<int32_t>(static_cast<uint32_t>(list[i].key_score) << 4) | i;
                }
                for (int i = 0; i < n; ++i) {
                    int best_idx = i;
                    int32_t best_k = keys[i];
                    for (int j = i + 1; j < n; ++j) {
                        if (keys[j] < best_k) {
                            best_k = keys[j];
                            best_idx = j;
                        }
                    }
                    if (best_idx != i) keys[best_idx] = keys[i];
                    const auto& e = list[best_k & 15];
                    uint64_t c_key = 0ULL;
                    if (e.cP != 0ULL && local_tt != nullptr) {
                        c_key = hash_board(e.cP, e.cO);
                        local_tt->prefetch(c_key, child_emp);
                    }
                    if (try_child(e.sq, e.cP, e.cO, e.opp_moves, c_key)) {
                        if constexpr (!IsSeven) { if (aborted) return SCORE_ABORT; }
                        break;
                    }
                }
            }
        }
    }

    if constexpr (!IsSeven) { if (aborted) return SCORE_ABORT; }
    if (!is_forced && local_tt != nullptr) {
        local_tt->store_7_10(key, empties, (best > alpha) ? best : -65, (best <= alpha) ? best : 65, best_sq);
    }
    return best;
}

inline int solve_local_endgame_7_10_nws(uint64_t P, uint64_t O, int alpha,
                                        uint32_t par_emp, LocalSearchCtx* ctx,
                                        uint64_t pre_moves, uint64_t pre_key) noexcept {
    const int empties = static_cast<int>(par_emp >> 8);
    if (empties == 7) {
        return solve_local_endgame_7_10_nws_spec<true>(P, O, alpha, par_emp, ctx, pre_moves, pre_key);
    }
    return solve_local_endgame_7_10_nws_spec<false>(P, O, alpha, par_emp, ctx, pre_moves, pre_key);
}
#endif

template <bool IsNWS>
inline int solve_local_endgame_7_10_impl(uint64_t P, uint64_t O, int alpha, int beta,
                                         uint8_t parity, int empties, uint64_t& nodes,
                                         const AbortGuard& abort,
                                         LocalEndgameTT* local_tt,
                                         uint64_t pre_moves = ~0ULL,
                                         uint64_t el64 = 0ULL,
                                         uint32_t qcnt16 = 0u,
                                         uint64_t pre_key = 0ULL) noexcept {
    if (empties <= 4) {
        return dispatch_last_le4(P, O, alpha, beta, parity, empties, nodes);
    }
    if (empties <= 6) {
#if !P2C_SHALLOW_BITMASK_PARITY
        if (el64 == 0ULL) build_empties_64(~(P | O), el64, qcnt16);
#endif
        return (empties == 5)
            ? solve_shallow_5_6_packed<IsNWS, 5>(P, O, alpha, beta, parity,
                                                 el64, qcnt16, false, nodes, pre_moves, local_tt, pre_key)
            : solve_shallow_5_6_packed<IsNWS, 6>(P, O, alpha, beta, parity,
                                                 el64, qcnt16, false, nodes, pre_moves, local_tt, pre_key);
    }
#if P2C_SHALLOW_BITMASK_PARITY && P2C_FAST_LOCAL_MO
    if constexpr (IsNWS) {
        (void)beta; (void)el64; (void)qcnt16;
        LocalSearchCtx ctx{nodes, &abort, local_tt};
        const uint32_t pe = static_cast<uint32_t>(parity) | (static_cast<uint32_t>(empties) << 8);
        const int sc = solve_local_endgame_7_10_nws(P, O, alpha, pe, &ctx, pre_moves, pre_key);
        nodes = ctx.nodes;
        return sc;
    }
#endif
    if (empties >= 9 && abort.check(nodes)) return SCORE_ABORT;

#if !P2C_SHALLOW_BITMASK_PARITY
    if (empties <= 8 && el64 == 0ULL) {
        build_empties_64(~(P | O), el64, qcnt16);
    }
#endif

    if (pre_moves != ~0ULL && pre_moves != 0ULL && (pre_moves & (pre_moves - 1)) == 0ULL) {
        ++nodes;
        const int sq = bb::ctz(pre_moves);
        const uint64_t fl = bb::calc_flip_unchecked(P, O, sq);
        const uint64_t cP = O ^ fl;
        if (cP == 0ULL) return 64;
        const uint64_t cO = P ^ fl ^ (1ULL << sq);
        const uint8_t c_par = static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]);
        if (empties == 7) {
            uint64_t c_key6 = 0ULL;
            if constexpr (6 >= kLocalTTMinEmpties) {
                if (local_tt != nullptr) {
                    c_key6 = hash_board(cP, cO);
                    local_tt->prefetch(c_key6, 6);
                }
            }
#if P2C_SHALLOW_BITMASK_PARITY
            return -solve_shallow_5_6_packed<IsNWS, 6>(
                cP, cO, -beta, -alpha, c_par,
                0ULL, 0u,
                false, nodes, ~0ULL, local_tt, c_key6
            );
#else
            const int idx_el = find_empty_idx_64(el64, sq);
            return -solve_shallow_5_6_packed<IsNWS, 6>(
                cP, cO, -beta, -alpha, c_par,
                remove_empty_64(el64, idx_el), qcnt16 - QUADRANT_DEC[sq],
                false, nodes, ~0ULL, local_tt, c_key6
            );
#endif
        }
        uint64_t c_el = 0ULL;
        uint32_t c_qc = 0u;
#if !P2C_SHALLOW_BITMASK_PARITY
        if (empties == 8) {
            const int idx_el = find_empty_idx_64(el64, sq);
            c_el = remove_empty_64(el64, idx_el);
            c_qc = qcnt16 - QUADRANT_DEC[sq];
        }
#endif
        const int sc = solve_local_endgame_7_10_impl<IsNWS>(
            cP, cO, -beta, -alpha, c_par, empties - 1,
            nodes, abort, local_tt, ~0ULL, c_el, c_qc, 0ULL
        );
        return (std::abs(sc) >= SCORE_ABORT) ? SCORE_ABORT : -sc;
    }

    ++nodes;
    const uint64_t key = (local_tt != nullptr) ? ((pre_key != 0ULL) ? pre_key : hash_board(P, O)) : 0ULL;
    if (local_tt != nullptr && pre_key == 0ULL) {
        local_tt->prefetch(key, empties);
    }

    int stab_score = 0;
    if constexpr (IsNWS) {
        if (eg_stability_cutoff_nws(P, O, alpha, empties, stab_score)) {
            return stab_score;
        }
    } else {
        if (stability_cutoff(P, O, alpha, beta, empties, stab_score)) {
            return stab_score;
        }
    }

    uint8_t tt_m1 = MOVE_NONE;
    uint8_t tt_m2 = MOVE_NONE;
    if (local_tt != nullptr) {
        int l_lo = -65, l_hi = 65;
        if (local_tt->probe(key, empties, l_lo, l_hi, tt_m1, tt_m2)) {
            if (l_lo > -65 && l_lo >= beta) return l_lo;
            if (l_hi < 65  && l_hi <= alpha) return l_hi;
            if (l_lo > -65 && l_hi < 65 && l_lo == l_hi) return l_lo;
            if constexpr (!IsNWS) {
                if (l_lo > alpha) alpha = l_lo;
                if (l_hi < beta)  beta  = l_hi;
                if (alpha >= beta) return (l_lo > -65) ? l_lo : l_hi;
            }
        }
    }

    uint64_t moves = (pre_moves != ~0ULL) ? pre_moves : bb::get_moves(P, O);
    if (moves == 0ULL) {
        const uint64_t opp_moves = bb::get_moves(O, P);
        if (opp_moves == 0ULL) {
            return final_disc_diff(P, O);
        }
        const int sc = solve_local_endgame_7_10_impl<IsNWS>(
            O, P, -beta, -alpha, parity, empties,
            nodes, abort, local_tt, opp_moves, el64, qcnt16, 0ULL
        );
        if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
        return -sc;
    }

    const bool is_forced = ((moves & (moves - 1)) == 0ULL);
    const int  a0        = alpha;
    const int  b0        = beta;
    const int  child_emp = empties - 1;
    int best             = -65;
    uint8_t best_sq      = MOVE_NONE;
    bool aborted         = false;

    auto try_child = [&](int sq, uint64_t cP, uint64_t cO, uint64_t c_moves, uint64_t c_key = 0ULL) __attribute__((always_inline)) -> bool {
        if (cP == 0ULL) {
            best = 64;
            best_sq = static_cast<uint8_t>(sq);
            return (64 >= beta);
        }
        const uint8_t c_par = static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]);
        int sc;
        if (child_emp == 6) {
#if P2C_SHALLOW_BITMASK_PARITY
            sc = -solve_shallow_5_6_packed<IsNWS, 6>(
                cP, cO, -beta, -alpha, c_par,
                0ULL, 0u,
                false, nodes, c_moves, local_tt, c_key
            );
#else
            const int idx_el = find_empty_idx_64(el64, sq);
            sc = -solve_shallow_5_6_packed<IsNWS, 6>(
                cP, cO, -beta, -alpha, c_par,
                remove_empty_64(el64, idx_el), qcnt16 - QUADRANT_DEC[sq],
                false, nodes, c_moves, local_tt, c_key
            );
#endif
        } else {
            uint64_t c_el = 0ULL;
            uint32_t c_qc = 0u;
#if !P2C_SHALLOW_BITMASK_PARITY
            if (empties == 8) {
                const int idx_el = find_empty_idx_64(el64, sq);
                c_el = remove_empty_64(el64, idx_el);
                c_qc = qcnt16 - QUADRANT_DEC[sq];
            }
#endif
            sc = solve_local_endgame_7_10_impl<IsNWS>(
                cP, cO, -beta, -alpha, c_par, child_emp,
                nodes, abort, local_tt, c_moves, c_el, c_qc, c_key
            );
            if (std::abs(sc) >= SCORE_ABORT) {
                aborted = true;
                return true;
            }
            sc = -sc;
        }
        if (sc > best) {
            best = sc;
            best_sq = static_cast<uint8_t>(sq);
            if constexpr (IsNWS) {
                if (best > alpha) return true;
            } else {
                if (best > alpha) {
                    alpha = best;
                    if (alpha >= beta) return true;
                }
            }
        }
        return false;
    };

    bool cutoff = false;
    if (tt_m1 < 64 && ((moves >> tt_m1) & 1ULL)) {
        moves &= ~(1ULL << tt_m1);
        const uint64_t fl = bb::calc_flip_unchecked(P, O, tt_m1);
        const uint64_t cP = O ^ fl;
        const uint64_t cO = P ^ fl ^ (1ULL << tt_m1);
        uint64_t c_key = 0ULL;
        if (cP != 0ULL && child_emp >= kLocalTTMinEmpties && local_tt != nullptr) {
            c_key = hash_board(cP, cO);
            local_tt->prefetch(c_key, child_emp);
        }
        cutoff = try_child(tt_m1, cP, cO, ~0ULL, c_key);
        if (aborted) return SCORE_ABORT;
    }
    if (!cutoff && tt_m2 < 64 && tt_m2 != tt_m1 && ((moves >> tt_m2) & 1ULL)) {
        moves &= ~(1ULL << tt_m2);
        const uint64_t fl = bb::calc_flip_unchecked(P, O, tt_m2);
        const uint64_t cP = O ^ fl;
        const uint64_t cO = P ^ fl ^ (1ULL << tt_m2);
        uint64_t c_key = 0ULL;
        if (cP != 0ULL && child_emp >= kLocalTTMinEmpties && local_tt != nullptr) {
            c_key = hash_board(cP, cO);
            local_tt->prefetch(c_key, child_emp);
        }
        cutoff = try_child(tt_m2, cP, cO, ~0ULL, c_key);
        if (aborted) return SCORE_ABORT;
    }

    if (!cutoff && moves != 0ULL) {
        if ((moves & (moves - 1)) == 0ULL) {
            const int sq = bb::ctz(moves);
            const uint64_t fl = bb::calc_flip_unchecked(P, O, sq);
            (void)try_child(sq, O ^ fl, P ^ fl ^ (1ULL << sq), ~0ULL, 0ULL);
            if (aborted) return SCORE_ABORT;
        } else {
#if P2C_FAST_LOCAL_MO
            struct Entry710 {
                uint64_t cP;
                uint64_t cO;
                uint64_t opp_moves;
                int      key_score;
                uint8_t  sq;
            };
            static_assert(sizeof(Entry710) == 32, "Entry710 must be 32 bytes");

            const uint64_t lone_q_bb = bb::lone_empties_gpr(~(P | O));
            Entry710 list[12];
            int n = 0;
            const bb::FastFlipContext fctx(P, O);
            uint64_t m = moves;
            while (m) {
                const int sq = bb::ctz(m);
                m &= (m - 1);
                const uint64_t fl = fctx.calc_flip_unchecked(sq);
                const uint64_t cP = O ^ fl;
                if (cP == 0ULL) {
                    if (64 >= beta) {
                        if (!is_forced && local_tt != nullptr) {
                            local_tt->store(key, empties, 64, 64, static_cast<uint8_t>(sq));
                        }
                        return 64;
                    }
                    list[n++] = Entry710{0ULL, P ^ fl ^ (1ULL << sq), 0ULL, -(1 << 30), static_cast<uint8_t>(sq)};
                    continue;
                }
                const uint64_t cO = P ^ fl ^ (1ULL << sq);
                const uint64_t opp_moves = bb::get_moves(cP, cO);
                if ((opp_moves == 0ULL) || ((opp_moves & (opp_moves - 1)) == 0ULL && (opp_moves & kCornerMask) == 0ULL)) {
                    if (try_child(sq, cP, cO, opp_moves, 0ULL)) {
                        if (aborted) return SCORE_ABORT;
                        cutoff = true;
                        break;
                    }
                    continue;
                }
                const int opp_mob   = bb::popcount(opp_moves) + bb::popcount_corners(opp_moves);
                const int par_bonus = ((lone_q_bb >> sq) & 1ULL) ? 384 : ((parity & QUADRANT_BIT[sq]) ? 192 : 0);
                const int key_score = opp_mob * 512 - par_bonus - EG_SQUARE_VALUE[sq] * 4;
                list[n++] = Entry710{cP, cO, opp_moves, key_score, static_cast<uint8_t>(sq)};
            }

            if (!cutoff) {
                uint8_t ord[12];
                for (int i = 0; i < n; ++i) ord[i] = static_cast<uint8_t>(i);
                for (int i = 0; i < n; ++i) {
                    int best_idx = i;
                    int best_ks = list[ord[i]].key_score;
                    for (int j = i + 1; j < n; ++j) {
                        const int ks = list[ord[j]].key_score;
                        if (ks < best_ks) {
                            best_ks = ks;
                            best_idx = j;
                        }
                    }
                    if (best_idx != i) std::swap(ord[i], ord[best_idx]);
                    const auto& e = list[ord[i]];
                    uint64_t c_key = 0ULL;
                    if (e.cP != 0ULL && child_emp >= kLocalTTMinEmpties && local_tt != nullptr && (child_emp != 5 || kUseLocalTT5NWS)) {
                        c_key = hash_board(e.cP, e.cO);
                        local_tt->prefetch(c_key, child_emp);
                    }
                    if (try_child(e.sq, e.cP, e.cO, e.opp_moves, c_key)) {
                        if (aborted) return SCORE_ABORT;
                        break;
                    }
                }
            }
#else
            struct Entry710 {
                uint64_t cP;
                uint64_t cO;
                uint64_t opp_moves;
                uint64_t c_key;
                int      key_score;
                uint8_t  sq;
            };

            [[maybe_unused]] uint32_t odd_mask = 0u, lone_mask = 0u;
            uint64_t lone_q_bb = 0ULL;
#if !P2C_SHALLOW_BITMASK_PARITY
            if (empties <= 8) {
                decode_qcnt_masks(qcnt16, odd_mask, lone_mask);
            } else {
                lone_q_bb = bb::lone_empties_gpr(~(P | O));
            }
#else
            lone_q_bb = bb::lone_empties_gpr(~(P | O));
#endif

            Entry710 list[MAX_MOVES];
            int n = 0;
            const bb::FastFlipContext fctx(P, O);
            uint64_t m = moves;
            while (m) {
                const int sq = bb::ctz(m);
                m &= (m - 1);
                const uint64_t fl = fctx.calc_flip_unchecked(sq);
                const uint64_t cP = O ^ fl;
                if (cP == 0ULL) {
                    if (64 >= beta) {
                        if (!is_forced && local_tt != nullptr) {
                            local_tt->store(key, empties, 64, 64, static_cast<uint8_t>(sq));
                        }
                        return 64;
                    }
                    list[n++] = Entry710{0ULL, P ^ fl ^ (1ULL << sq), 0ULL, 0ULL, -(1 << 30), static_cast<uint8_t>(sq)};
                    continue;
                }
                const uint64_t cO = P ^ fl ^ (1ULL << sq);

                if (empties == 7) {
                    const uint64_t opp_moves = bb::get_moves(cP, cO);
                    if ((opp_moves == 0ULL) || ((opp_moves & (opp_moves - 1)) == 0ULL && (opp_moves & kCornerMask) == 0ULL)) {
                        if (try_child(sq, cP, cO, opp_moves, 0ULL)) {
                            if (aborted) return SCORE_ABORT;
                            cutoff = true;
                            break;
                        }
                        continue;
                    }
                    uint64_t c_key = 0ULL;
                    if constexpr (6 >= kLocalTTMinEmpties) {
                        if (local_tt != nullptr) {
                            c_key = hash_board(cP, cO);
                            local_tt->prefetch(c_key, 6);
                        }
                    }
                    const int opp_mob   = bb::popcount(opp_moves) + bb::popcount_corners(opp_moves);
#if !P2C_SHALLOW_BITMASK_PARITY
                    const uint32_t qbit = QUADRANT_BIT[sq];
                    const int par_bonus = (lone_mask & qbit) ? 384 : ((odd_mask & qbit) ? 192 : 0);
#else
                    const int par_bonus = ((lone_q_bb >> sq) & 1ULL) ? 384 : ((parity & QUADRANT_BIT[sq]) ? 192 : 0);
#endif
                    const int key_score = opp_mob * 512 - par_bonus - EG_SQUARE_VALUE[sq] * 4;
                    list[n++] = Entry710{cP, cO, opp_moves, c_key, key_score, static_cast<uint8_t>(sq)};
                } else {
                    uint64_t pot_bb = 0ULL;
                    const uint64_t opp_moves = bb::get_moves_and_potential(cP, cO, pot_bb);
                    if ((opp_moves == 0ULL) || ((opp_moves & (opp_moves - 1)) == 0ULL && (opp_moves & kCornerMask) == 0ULL)) {
                        if (try_child(sq, cP, cO, opp_moves, 0ULL)) {
                            if (aborted) return SCORE_ABORT;
                            cutoff = true;
                            break;
                        }
                        continue;
                    }
                    uint64_t c_key = 0ULL;
                    if (child_emp >= kLocalTTMinEmpties && local_tt != nullptr) {
                        c_key = hash_board(cP, cO);
                        local_tt->prefetch(c_key, child_emp);
                    }
                    const int opp_mob = bb::popcount(opp_moves) + bb::popcount_corners(opp_moves);
                    const int pot_mob = bb::popcount(pot_bb) + bb::popcount_corners(pot_bb);
                    const int c_stab  = get_corner_stability(cO);
                    int par_bonus;
#if !P2C_SHALLOW_BITMASK_PARITY
                    if (empties == 8) {
                        const uint32_t qbit = QUADRANT_BIT[sq];
                        par_bonus = (lone_mask & qbit) ? 384 : ((odd_mask & qbit) ? 192 : 0);
                    } else {
                        par_bonus = ((lone_q_bb >> sq) & 1ULL) ? 384 : ((parity & QUADRANT_BIT[sq]) ? 192 : 0);
                    }
#else
                    par_bonus = ((lone_q_bb >> sq) & 1ULL) ? 384 : ((parity & QUADRANT_BIT[sq]) ? 192 : 0);
#endif
                    const int key_score = opp_mob * 512
                                        + pot_mob * 48
                                        - c_stab * 128
                                        - par_bonus
                                        - EG_SQUARE_VALUE[sq] * 4;
                    list[n++] = Entry710{cP, cO, opp_moves, c_key, key_score, static_cast<uint8_t>(sq)};
                }
            }

            if (!cutoff) {
                uint8_t ord[12];
                for (int i = 0; i < n; ++i) ord[i] = static_cast<uint8_t>(i);
                for (int i = 0; i < n; ++i) {
                    int best_idx = i;
                    int best_ks = list[ord[i]].key_score;
                    for (int j = i + 1; j < n; ++j) {
                        const int ks = list[ord[j]].key_score;
                        if (ks < best_ks) {
                            best_ks = ks;
                            best_idx = j;
                        }
                    }
                    if (best_idx != i) std::swap(ord[i], ord[best_idx]);
                    const auto& e = list[ord[i]];
                    if (try_child(e.sq, e.cP, e.cO, e.opp_moves, e.c_key)) {
                        if (aborted) return SCORE_ABORT;
                        break;
                    }
                }
            }
#endif
        }
    }

    if (aborted) return SCORE_ABORT;
    if (!is_forced && local_tt != nullptr) {
        local_tt->store(key, empties, (best > a0) ? best : -65, (best < b0) ? best : 65, best_sq);
    }
    return best;
}

inline int solve_local_endgame_7_10(uint64_t P, uint64_t O, int alpha, int beta,
                                    uint8_t parity, int empties, uint64_t& nodes,
                                    const AbortGuard& abort,
                                    LocalEndgameTT* local_tt,
                                    uint64_t pre_moves = ~0ULL,
                                    uint64_t pre_key = 0ULL) noexcept {
    if (beta == alpha + 1) {
        return solve_local_endgame_7_10_impl<true>(P, O, alpha, beta, parity, empties,
                                                   nodes, abort, local_tt, pre_moves, 0ULL, 0u, pre_key);
    }
    return solve_local_endgame_7_10_impl<false>(P, O, alpha, beta, parity, empties,
                                                nodes, abort, local_tt, pre_moves, 0ULL, 0u, pre_key);
}

inline int solve_endgame_no_tt_abort(uint64_t P, uint64_t O, int alpha, int beta,
                                     uint8_t parity, int empties, uint64_t& nodes,
                                     const AbortGuard& abort,
                                     uint64_t pre_moves = ~0ULL) noexcept {
    if (empties <= 4) {
        return dispatch_last_le4(P, O, alpha, beta, parity, empties, nodes);
    }
    if (empties <= 6) {
        return solve_shallow_5_6(P, O, alpha, beta, parity, empties, ~(P | O), false, nodes, pre_moves, nullptr);
    }
    return solve_local_endgame_7_10(P, O, alpha, beta, parity, empties, nodes, abort, nullptr, pre_moves);
}

struct EndgameMoveEntry {
    uint64_t cP;
    uint64_t cO;
    uint64_t opp_moves;
    uint64_t pot_bb = ~0ULL;
    uint64_t key;
    int key_score;
    int etc_bonus;
    uint8_t sq;
};

inline int32_t shallow_mo_1ply_ab(uint64_t cP, uint64_t cO, uint64_t opp_moves, int c_emp,
                                  const eval::EndgameMoEval* mo_eval,
                                  const eval::EndgameMoEval::D1State* st1_ptr,
                                  int32_t sort_alpha, int32_t sort_beta,
                                  uint64_t& nodes) noexcept {
    ++nodes;
    if (opp_moves == 0ULL) {
        if (bb::get_moves(cO, cP) == 0ULL) {
            return final_disc_diff(cP, cO) * SCORE_UNIT;
        }
        return -mo_eval->evaluate(cO, cP, c_emp);
    }

    const uint64_t phases[2] = {opp_moves & kCornerMask, opp_moves & ~kCornerMask};
    int32_t best = -SCORE_INF;
    for (int ph = 0; ph < 2; ++ph) {
        uint64_t om = phases[ph];
        while (om) {
            const int osq = bb::ctz(om);
            om &= (om - 1);
            const uint64_t ofl = bb::calc_flip_unchecked(cP, cO, osq);
            const uint64_t gcP = cO ^ ofl;
            int32_t sc_o;
            ++nodes;
            if (gcP == 0ULL) {
                sc_o = SCORE_MAX;
            } else if (st1_ptr != nullptr) {
                sc_o = -mo_eval->evaluate_d1_child(*st1_ptr, osq, ofl, c_emp - 1);
            } else {
                const uint64_t gcO = cP ^ ofl ^ (1ULL << osq);
                sc_o = -mo_eval->evaluate(gcP, gcO, c_emp - 1);
            }
            if (sc_o > best) {
                best = sc_o;
                if (best >= sort_beta) return best;
                if (best > sort_alpha) sort_alpha = best;
            }
        }
    }
    return best;
}

inline int32_t shallow_mo_1ply_ab_v3(uint64_t cP, uint64_t cO, uint64_t opp_moves, int c_emp,
                                     const eval::EndgameMoEval* mo_eval,
                                     const eval::EndgameMoEval::MoState3& child_st,
                                     int32_t sort_alpha, int32_t sort_beta,
                                     uint64_t& nodes) noexcept {
    ++nodes;
    if (opp_moves == 0ULL) {
        if (bb::get_moves(cO, cP) == 0ULL) {
            return final_disc_diff(cP, cO) * SCORE_UNIT;
        }
        return -mo_eval->evaluate_state_v3(eval::EndgameMoEval::invert_v3(child_st), c_emp);
    }

    const eval::EndgameMoEval::MoState3 inv_c = eval::EndgameMoEval::invert_v3(child_st);
    const uint64_t empty_c = (~(cP | cO)) & kCornerMask;
    const uint64_t bad_x = ((empty_c & 0x0000000000000001ULL) << 9)
                         | ((empty_c & 0x0000000000000080ULL) << 7)
                         | ((empty_c & 0x0100000000000000ULL) >> 7)
                         | ((empty_c & 0x8000000000000000ULL) >> 9);
    const uint64_t phases[3] = {
        opp_moves & kCornerMask,
        opp_moves & ~(kCornerMask | bad_x),
        opp_moves & bad_x
    };
    int32_t best = -SCORE_INF;
    const bb::FastFlipContext fctx(cP, cO);
    const int8_t* mo_w = mo_eval->stage_weights_v3(c_emp - 1);
    const int32_t mo_b = mo_eval->stage_bias_v3(c_emp - 1);
    for (int ph = 0; ph < 3; ++ph) {
        uint64_t om = phases[ph];
        while (om) {
            const int osq = bb::ctz(om);
            om &= (om - 1);
            const uint64_t ofl = fctx.calc_flip_unchecked(osq);
            const uint64_t gcP = cO ^ ofl;
            int32_t sc_o;
            ++nodes;
            if (gcP == 0ULL) {
                sc_o = SCORE_MAX;
            } else {
                sc_o = -eval::EndgameMoEval::step_and_eval_v3(inv_c, osq, ofl, mo_w, mo_b);
            }
            if (sc_o > best) {
                best = sc_o;
                if (best >= sort_beta) return best;
                if (best > sort_alpha) sort_alpha = best;
            }
        }
    }
    return best;
}

inline int32_t shallow_mo_2ply_ab_v3(uint64_t cP, uint64_t cO, uint64_t opp_moves, int c_emp,
                                     const eval::EndgameMoEval* mo_eval,
                                     const eval::EndgameMoEval::MoState3& child_st,
                                     int32_t sort_alpha, int32_t sort_beta,
                                     uint64_t& nodes) noexcept {
    ++nodes;
    if (opp_moves == 0ULL) {
        const uint64_t gc_moves = bb::get_moves(cO, cP);
        if (gc_moves == 0ULL) {
            return final_disc_diff(cP, cO) * SCORE_UNIT;
        }
        return -shallow_mo_1ply_ab_v3(cO, cP, gc_moves, c_emp, mo_eval,
                                      eval::EndgameMoEval::invert_v3(child_st),
                                      -sort_beta, -sort_alpha, nodes);
    }

    const eval::EndgameMoEval::MoState3 inv_c = eval::EndgameMoEval::invert_v3(child_st);
    const uint64_t empty_c = (~(cP | cO)) & kCornerMask;
    const uint64_t bad_x = ((empty_c & 0x0000000000000001ULL) << 9)
                         | ((empty_c & 0x0000000000000080ULL) << 7)
                         | ((empty_c & 0x0100000000000000ULL) >> 7)
                         | ((empty_c & 0x8000000000000000ULL) >> 9);
    const uint64_t phases[3] = {
        opp_moves & kCornerMask,
        opp_moves & ~(kCornerMask | bad_x),
        opp_moves & bad_x
    };
    int32_t best = -SCORE_INF;
    const bb::FastFlipContext fctx(cP, cO);
    for (int ph = 0; ph < 3; ++ph) {
        uint64_t om = phases[ph];
        while (om) {
            const int osq = bb::ctz(om);
            om &= (om - 1);
            const uint64_t ofl = fctx.calc_flip_unchecked(osq);
            const uint64_t gcP = cO ^ ofl;
            int32_t sc_o;
            if (gcP == 0ULL) {
                ++nodes;
                sc_o = SCORE_MAX;
            } else {
                const uint64_t gcO = cP ^ ofl ^ (1ULL << osq);
                const uint64_t gc_moves = bb::get_moves(gcP, gcO);
                const auto gc_st = eval::EndgameMoEval::step_from_inv_v3(inv_c, osq, ofl);
                sc_o = -shallow_mo_1ply_ab_v3(gcP, gcO, gc_moves, c_emp - 1, mo_eval, gc_st,
                                              -sort_beta, -std::max(sort_alpha, best), nodes);
            }
            if (sc_o > best) {
                best = sc_o;
                if (best >= sort_beta) return best;
                if (best > sort_alpha) sort_alpha = best;
            }
        }
    }
    return best;
}

inline int32_t shallow_mo_2ply_ab(uint64_t cP, uint64_t cO, uint64_t opp_moves, int c_emp,
                                  const eval::EndgameMoEval* mo_eval,
                                  const eval::EndgameMoEval::D1State* st1_ptr,
                                  int32_t sort_alpha, int32_t sort_beta,
                                  uint64_t& nodes) noexcept {
    ++nodes;
    if (opp_moves == 0ULL) {
        const uint64_t gc_moves = bb::get_moves(cO, cP);
        if (gc_moves == 0ULL) {
            return final_disc_diff(cP, cO) * SCORE_UNIT;
        }
        eval::EndgameMoEval::D1State pass_st{};
        const eval::EndgameMoEval::D1State* pass_ptr = nullptr;
        if (st1_ptr != nullptr) {
            eval::EndgameMoEval::prepare_d1_state(cO, cP, pass_st);
            pass_ptr = &pass_st;
        }
        return -shallow_mo_1ply_ab(cO, cP, gc_moves, c_emp, mo_eval, pass_ptr, -sort_beta, -sort_alpha, nodes);
    }

    const uint64_t phases[2] = {opp_moves & kCornerMask, opp_moves & ~kCornerMask};
    int32_t best = -SCORE_INF;
    eval::EndgameMoEval::D1State st2{};
    for (int ph = 0; ph < 2; ++ph) {
        uint64_t om = phases[ph];
        while (om) {
            const int osq = bb::ctz(om);
            om &= (om - 1);
            const uint64_t ofl = bb::calc_flip_unchecked(cP, cO, osq);
            const uint64_t gcP = cO ^ ofl;
            int32_t sc_o;
            if (gcP == 0ULL) {
                ++nodes;
                sc_o = SCORE_MAX;
            } else {
                const uint64_t gcO = cP ^ ofl ^ (1ULL << osq);
                const uint64_t gc_moves = bb::get_moves(gcP, gcO);
                if (st1_ptr != nullptr) {
                    eval::EndgameMoEval::step_d1_state(*st1_ptr, osq, ofl, st2);
                    sc_o = -shallow_mo_1ply_ab(gcP, gcO, gc_moves, c_emp - 1, mo_eval, &st2,
                                               -sort_beta, -std::max(sort_alpha, best), nodes);
                } else {
                    sc_o = -shallow_mo_1ply_ab(gcP, gcO, gc_moves, c_emp - 1, mo_eval, nullptr,
                                               -sort_beta, -std::max(sort_alpha, best), nodes);
                }
            }
            if (sc_o > best) {
                best = sc_o;
                if (best >= sort_beta) return best;
                if (best > sort_alpha) sort_alpha = best;
            }
        }
    }
    return best;
}

__attribute__((noinline))
inline void score_endgame_moves_abort_legacy(EndgameMoveEntry list[MAX_MOVES], int n,
                                             uint64_t P, uint64_t O, int alpha, int tt_upper,
                                             uint8_t parity, int empties, uint64_t& nodes, int tid,
                                             const eval::EndgameMoEval* mo_eval,
                                             const LocalEndgameTT* local_tt) noexcept {
    const bool use_v2_delta = (mo_eval != nullptr && mo_eval->is_v2() && empties >= kMoEvalMinEmpties);

    eval::EndgameMoEval::D1State st0{};
    if (use_v2_delta) {
        eval::EndgameMoEval::prepare_d1_state(P, O, st0);
    }

    const bool want_1ply = (mo_eval != nullptr && empties >= kMo1PlyMinEmpties && tt_upper >= alpha);
    const int eval_w = (empties >= 20) ? 160 : ((empties >= 16) ? 128 : 96);
    const int32_t sort_alpha = std::clamp<int32_t>((-alpha - 6) * SCORE_UNIT, -SCORE_MAX, SCORE_MAX - 128);
    const int32_t sort_beta  = std::clamp<int32_t>((-alpha + 8) * SCORE_UNIT, -SCORE_MAX + 128, SCORE_MAX);

    const uint64_t lone_q_bb = bb::lone_empties_gpr(~(P | O));
    const uint8_t k0 = (local_tt != nullptr) ? local_tt->killer0(empties) : MOVE_NONE;
    const uint8_t k1 = (local_tt != nullptr) ? local_tt->killer1(empties) : MOVE_NONE;

    int eval_terms[MAX_MOVES]{};
    for (int i = 0; i < n; ++i) {
        const uint64_t cP = list[i].cP;
        const uint64_t cO = list[i].cO;
        const int sq = list[i].sq;
        const uint64_t fl = (cP ^ O);
        uint64_t pot_bb = 0ULL;
        uint64_t opp_moves;
        if (list[i].opp_moves != ~0ULL) {
            opp_moves = list[i].opp_moves;
            pot_bb = (list[i].pot_bb != ~0ULL) ? list[i].pot_bb : bb::get_potential_mobility_bb(cP, cO);
        } else {
            opp_moves = bb::get_moves_and_potential(cP, cO, pot_bb);
            list[i].opp_moves = opp_moves;
            list[i].pot_bb = pot_bb;
        }
        const int opp_mob = bb::popcount(opp_moves) + bb::popcount_corners(opp_moves);
        const int pot_mob = bb::popcount(pot_bb) + bb::popcount_corners(pot_bb);
        const int c_stab  = get_corner_stability(cO);
        const bool is_lone = ((lone_q_bb >> sq) & 1ULL) != 0ULL;
        const bool is_odd  = (parity & QUADRANT_BIT[sq]) != 0u;

        int eval_term = 0;
        if (empties >= kMoEvalMinEmpties) {
            if (mo_eval != nullptr) {
                ++nodes;
                const int32_t opp_eval = use_v2_delta
                    ? mo_eval->evaluate_d1_child(st0, sq, fl, empties - 1)
                    : mo_eval->evaluate(cP, cO, empties - 1);
                eval_term = (static_cast<int>(opp_eval) * eval_w) >> 7;
            } else if (empties >= 13) {
                const int d_ord = (empties >= 26) ? 3 : ((empties >= 20) ? 2 : 1);
                const int child_ord = shallow_order_ab(cP, cO, d_ord, -30000, 30000, nodes);
                eval_term = child_ord * 8;
            }
        }
        eval_terms[i] = eval_term;

        const int etc_term = list[i].etc_bonus * 8;
        int key_score;
        if (empties <= 10) {
            const int par_bonus = is_lone ? 384 : (is_odd ? 192 : 0);
            key_score = opp_mob * 512 + pot_mob * 48 - c_stab * 128 - par_bonus - EG_SQUARE_VALUE[sq] * 4 - etc_term;
        } else if (empties <= 14) {
            const int par_bonus = is_lone ? 256 : (is_odd ? 128 : 0);
            key_score = opp_mob * 384 + eval_term + pot_mob * 40 - c_stab * 96 - par_bonus - EG_SQUARE_VALUE[sq] * 3 - etc_term;
        } else if (empties <= 19) {
            const int par_bonus = is_lone ? 128 : (is_odd ? 64 : 0);
            key_score = opp_mob * 256 + eval_term + pot_mob * 32 - c_stab * 64 - par_bonus - EG_SQUARE_VALUE[sq] * 2 - etc_term;
        } else {
            const int par_bonus = is_lone ? 64 : (is_odd ? 32 : 0);
            key_score = opp_mob * 192 + eval_term + pot_mob * 24 - c_stab * 48 - par_bonus - EG_SQUARE_VALUE[sq] * 2 - etc_term;
        }
        if (static_cast<uint8_t>(sq) == k0)      key_score -= 160;
        else if (static_cast<uint8_t>(sq) == k1) key_score -= 80;
        if (tid > 0) {
            key_score += ((sq * 7 + tid * 13) & 7);
        }
        list[i].key_score = key_score;
    }

    if (want_1ply && n > 0) {
        const int top_k = std::min(n, 6);
        uint8_t top_idx[MAX_MOVES];
        for (int i = 0; i < n; ++i) top_idx[i] = static_cast<uint8_t>(i);
        for (int k = 0; k < top_k; ++k) {
            int bi = k;
            int bks = list[top_idx[k]].key_score;
            for (int j = k + 1; j < n; ++j) {
                const int ks = list[top_idx[j]].key_score;
                if (ks < bks) {
                    bks = ks;
                    bi = j;
                }
            }
            if (bi != k) std::swap(top_idx[k], top_idx[bi]);
        }
        int32_t best_opp_eval = SCORE_INF;
        for (int k = 0; k < top_k; ++k) {
            const int idx = static_cast<int>(top_idx[k]);
            const uint64_t cP = list[idx].cP;
            const uint64_t cO = list[idx].cO;
            const int sq = list[idx].sq;
            const uint64_t fl = (cP ^ O);
            const int32_t dyn_beta = (best_opp_eval < SCORE_INF - 512)
                ? std::max<int32_t>(sort_alpha + 1, std::min<int32_t>(sort_beta, best_opp_eval + 384))
                : sort_beta;
            eval::EndgameMoEval::D1State st1{};
            const eval::EndgameMoEval::D1State* st1_ptr = nullptr;
            if (use_v2_delta) {
                eval::EndgameMoEval::step_d1_state(st0, sq, fl, st1);
                st1_ptr = &st1;
            }
            const int32_t opp_eval1 = shallow_mo_1ply_ab(cP, cO, list[idx].opp_moves, empties - 1, mo_eval, st1_ptr,
                                                         sort_alpha, dyn_beta, nodes);
            if (opp_eval1 < best_opp_eval) best_opp_eval = opp_eval1;
            const int new_eval_term = (static_cast<int>(opp_eval1) * eval_w) >> 7;
            list[idx].key_score += (new_eval_term - eval_terms[idx]);
            eval_terms[idx] = new_eval_term;
        }
    }
}

inline void score_endgame_moves_abort(EndgameMoveEntry list[MAX_MOVES], int n,
                                      uint64_t P, uint64_t O, int alpha, int tt_upper,
                                      uint8_t parity, int empties, uint64_t& nodes, int tid,
                                      const eval::EndgameMoEval* mo_eval,
                                      const eval::EndgameMoEval::MoState3* inv_st3 = nullptr,
                                      eval::EndgameMoEval::MoState3* out_child_mo = nullptr,
                                      const LocalEndgameTT* local_tt = nullptr) noexcept {
    if (__builtin_expect(mo_eval == nullptr || !mo_eval->is_v3(), 0)) {
        score_endgame_moves_abort_legacy(list, n, P, O, alpha, tt_upper, parity, empties, nodes, tid, mo_eval, local_tt);
        return;
    }
    const bool use_v3_delta = (empties >= kMoEvalMinEmpties);

    eval::EndgameMoEval::MoState3 inv_st3_local{};
    if (use_v3_delta) {
        inv_st3_local = (inv_st3 != nullptr)
            ? *inv_st3
            : eval::EndgameMoEval::invert_v3(eval::EndgameMoEval::init_state_v3(P, O));
    }

    const bool want_1ply = (empties >= kMo1PlyMinEmpties && tt_upper >= alpha);
    const int eval_w = (empties >= 20) ? 160 : ((empties >= 16) ? 128 : 96);
    const int32_t sort_alpha = std::clamp<int32_t>((-alpha - 6) * SCORE_UNIT, -SCORE_MAX, SCORE_MAX - 128);
    const int32_t sort_beta  = std::clamp<int32_t>((-alpha + 8) * SCORE_UNIT, -SCORE_MAX + 128, SCORE_MAX);

    const uint64_t lone_q_bb = bb::lone_empties_gpr(~(P | O));
    const uint8_t k0 = (local_tt != nullptr) ? local_tt->killer0(empties) : MOVE_NONE;
    const uint8_t k1 = (local_tt != nullptr) ? local_tt->killer1(empties) : MOVE_NONE;

    int eval_terms[MAX_MOVES]{};
    const int8_t* mo_v3_w = use_v3_delta ? mo_eval->stage_weights_v3(empties - 1) : nullptr;
    const int32_t mo_v3_b = use_v3_delta ? mo_eval->stage_bias_v3(empties - 1) : 0;
    for (int i = 0; i < n; ++i) {
        const uint64_t cP = list[i].cP;
        const uint64_t cO = list[i].cO;
        const int sq = list[i].sq;
        const uint64_t fl = (cP ^ O);
        uint64_t pot_bb = 0ULL;
        uint64_t opp_moves;
        if (list[i].opp_moves != ~0ULL) {
            opp_moves = list[i].opp_moves;
            pot_bb = (list[i].pot_bb != ~0ULL) ? list[i].pot_bb : bb::get_potential_mobility_bb(cP, cO);
        } else {
            opp_moves = bb::get_moves_and_potential(cP, cO, pot_bb);
            list[i].opp_moves = opp_moves;
            list[i].pot_bb = pot_bb;
        }
        const int opp_mob = bb::popcount(opp_moves) + bb::popcount_corners(opp_moves);
        const int pot_mob = bb::popcount(pot_bb) + bb::popcount_corners(pot_bb);
        const int c_stab  = get_corner_stability(cO);
        const bool is_lone = ((lone_q_bb >> sq) & 1ULL) != 0ULL;
        const bool is_odd  = (parity & QUADRANT_BIT[sq]) != 0u;

        int eval_term = 0;
        if (use_v3_delta) {
            ++nodes;
            const int32_t opp_eval = eval::EndgameMoEval::step_and_eval_v3(
                inv_st3_local, sq, fl, mo_v3_w, mo_v3_b,
                (out_child_mo != nullptr) ? &out_child_mo[i] : nullptr);
            eval_term = (static_cast<int>(opp_eval) * eval_w) >> 7;
        }
        eval_terms[i] = eval_term;

        const int etc_term = list[i].etc_bonus * 8;
        int key_score;
        if (empties <= 10) {
            const int par_bonus = is_lone ? 384 : (is_odd ? 192 : 0);
            key_score = opp_mob * 512 + pot_mob * 48 - c_stab * 128 - par_bonus - EG_SQUARE_VALUE[sq] * 4 - etc_term;
        } else if (empties <= 14) {
            const int par_bonus = is_lone ? 256 : (is_odd ? 128 : 0);
            key_score = opp_mob * 384 + eval_term + pot_mob * 40 - c_stab * 96 - par_bonus - EG_SQUARE_VALUE[sq] * 3 - etc_term;
        } else if (empties <= 19) {
            const int par_bonus = is_lone ? 128 : (is_odd ? 64 : 0);
            key_score = opp_mob * 256 + eval_term + pot_mob * 32 - c_stab * 64 - par_bonus - EG_SQUARE_VALUE[sq] * 2 - etc_term;
        } else {
            const int par_bonus = is_lone ? 64 : (is_odd ? 32 : 0);
            key_score = opp_mob * 192 + eval_term + pot_mob * 24 - c_stab * 48 - par_bonus - EG_SQUARE_VALUE[sq] * 2 - etc_term;
        }
        if (static_cast<uint8_t>(sq) == k0)      key_score -= 160;
        else if (static_cast<uint8_t>(sq) == k1) key_score -= 80;
        if (tid > 0) {
            key_score += ((sq * 7 + tid * 13) & 7);
        }
        list[i].key_score = key_score;
    }

    if (want_1ply && n > 0) {
        const int top_k = std::min(n, 6);
        uint8_t top_idx[MAX_MOVES];
        for (int i = 0; i < n; ++i) top_idx[i] = static_cast<uint8_t>(i);
        for (int k = 0; k < top_k; ++k) {
            int bi = k;
            int bks = list[top_idx[k]].key_score;
            for (int j = k + 1; j < n; ++j) {
                const int ks = list[top_idx[j]].key_score;
                if (ks < bks) {
                    bks = ks;
                    bi = j;
                }
            }
            if (bi != k) std::swap(top_idx[k], top_idx[bi]);
        }
        int32_t best_opp_eval = SCORE_INF;
        for (int k = 0; k < top_k; ++k) {
            const int idx = static_cast<int>(top_idx[k]);
            const uint64_t cP = list[idx].cP;
            const uint64_t cO = list[idx].cO;
            const int sq = list[idx].sq;
            const uint64_t fl = (cP ^ O);
            const int32_t dyn_beta = (best_opp_eval < SCORE_INF - 512)
                ? std::max<int32_t>(sort_alpha + 1, std::min<int32_t>(sort_beta, best_opp_eval + 384))
                : sort_beta;
            const auto cst = (out_child_mo != nullptr)
                ? out_child_mo[idx]
                : eval::EndgameMoEval::step_from_inv_v3(inv_st3_local, sq, fl);
            const int32_t opp_eval1 = shallow_mo_1ply_ab_v3(cP, cO, list[idx].opp_moves, empties - 1, mo_eval,
                                                            cst, sort_alpha, dyn_beta, nodes);
            if (opp_eval1 < best_opp_eval) best_opp_eval = opp_eval1;
            const int new_eval_term = (static_cast<int>(opp_eval1) * eval_w) >> 7;
            list[idx].key_score += (new_eval_term - eval_terms[idx]);
            eval_terms[idx] = new_eval_term;
        }
        if (empties >= 21) {
            const int top2 = std::min(n, 6);
            for (int k = 0; k < top2; ++k) {
                int bi = k;
                int bks = list[top_idx[k]].key_score;
                for (int j = k + 1; j < n; ++j) {
                    const int ks = list[top_idx[j]].key_score;
                    if (ks < bks) {
                        bks = ks;
                        bi = j;
                    }
                }
                if (bi != k) std::swap(top_idx[k], top_idx[bi]);
            }
            int32_t best2 = SCORE_INF;
            for (int k = 0; k < top2; ++k) {
                const int idx = static_cast<int>(top_idx[k]);
                const uint64_t cP = list[idx].cP;
                const uint64_t cO = list[idx].cO;
                const int sq = list[idx].sq;
                const auto cst = (out_child_mo != nullptr)
                    ? out_child_mo[idx]
                    : eval::EndgameMoEval::step_from_inv_v3(inv_st3_local, sq, cP ^ O);
                const int32_t dyn_beta2 = (best2 < SCORE_INF - 512)
                    ? std::max<int32_t>(sort_alpha + 1, std::min<int32_t>(sort_beta, best2 + 384))
                    : sort_beta;
                const int32_t opp_eval2 = shallow_mo_2ply_ab_v3(
                    cP, cO, list[idx].opp_moves, empties - 1, mo_eval, cst, sort_alpha, dyn_beta2, nodes);
                if (opp_eval2 < best2) best2 = opp_eval2;
                const int new_eval_term2 = (static_cast<int>(opp_eval2) * eval_w) >> 7;
                list[idx].key_score += (new_eval_term2 - eval_terms[idx]);
                eval_terms[idx] = new_eval_term2;
            }
        }
    }
}

template <bool SingleThread = false, bool HasMo3 = false, bool IsNWS = true>
inline int solve_endgame_tt_abort_impl(uint64_t P, uint64_t O, int alpha, int beta,
                                       uint8_t parity, int empties,
                                       TranspositionTable& tt, uint8_t gen,
                                       uint64_t& nodes, const AbortGuard& abort,
                                       int tid,
                                       LocalEndgameTT* local_tt,
                                       const eval::EndgameMoEval* mo_eval,
                                       uint64_t pre_moves,
                                       [[maybe_unused]] eval::EndgameMoEval::MoState3 mo_st,
                                       uint64_t pre_key = 0ULL) noexcept {
    constexpr int kMinGlobal = SingleThread ? kGlobalTTMinEmptiesST : kGlobalTTMinEmpties;
    if (empties < kMinGlobal) {
        return solve_local_endgame_7_10(P, O, alpha, beta, parity, empties, nodes, abort, local_tt, pre_moves, pre_key);
    }
    if (abort.check(nodes)) return SCORE_ABORT;

    if (pre_moves != ~0ULL && pre_moves != 0ULL && (pre_moves & (pre_moves - 1)) == 0ULL) {
        ++nodes;
        const int sq = bb::ctz(pre_moves);
        const uint64_t fl = bb::calc_flip_unchecked(P, O, sq);
        const uint64_t cP = O ^ fl;
        if (cP == 0ULL) return 64;
        const uint64_t cO = P ^ fl ^ (1ULL << sq);
        const uint8_t c_par = static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]);
        int sc;
        if constexpr (HasMo3) {
            if (empties - 1 >= kMoEvalMinEmpties) {
                const auto c_mo = eval::EndgameMoEval::step_from_inv_v3(
                    eval::EndgameMoEval::invert_v3(mo_st), sq, fl);
                sc = solve_endgame_tt_abort_impl<SingleThread, true, IsNWS>(
                    cP, cO, -beta, -alpha, c_par, empties - 1, tt, gen, nodes, abort, tid, local_tt, mo_eval, ~0ULL, c_mo, 0ULL
                );
            } else {
                sc = solve_endgame_tt_abort_impl<SingleThread, false, IsNWS>(
                    cP, cO, -beta, -alpha, c_par, empties - 1, tt, gen, nodes, abort, tid, local_tt, mo_eval, ~0ULL,
                    eval::EndgameMoEval::MoState3{}, 0ULL
                );
            }
        } else {
            sc = solve_endgame_tt_abort_impl<SingleThread, false, IsNWS>(
                cP, cO, -beta, -alpha, c_par, empties - 1, tt, gen, nodes, abort, tid, local_tt, mo_eval, ~0ULL,
                eval::EndgameMoEval::MoState3{}, 0ULL
            );
        }
        return (std::abs(sc) >= SCORE_ABORT) ? SCORE_ABORT : -sc;
    }

    const uint64_t nodes_before = nodes;
    ++nodes;
    const uint64_t key = (pre_key != 0ULL) ? pre_key : hash_board(P, O);
    if (pre_key == 0ULL) tt.prefetch(key);

    int stab_score = 0;
    if constexpr (IsNWS) {
        if (eg_stability_cutoff_nws(P, O, alpha, empties, stab_score)) {
            return stab_score;
        }
    } else {
        if (stability_cutoff(P, O, alpha, beta, empties, stab_score)) {
            return stab_score;
        }
    }

    TTData td{};
    uint8_t tt_m1 = MOVE_NONE;
    uint8_t tt_m2 = MOVE_NONE;
    bool tt_m1_trusted = false;
    int tt_upper  = SCORE_INF;
    const bool tt_hit = SingleThread ? tt.probe_st(key, td) : tt.probe(key, td);
    if (tt_hit) {
        tt_m1 = td.best_move;
        tt_m2 = td.second_move;
        tt_m1_trusted = (td.is_exact || td.depth >= 4u);
        if (td.is_exact && td.mpc_level == 0) {
            if (td.score_hi < SCORE_INF) tt_upper = static_cast<int>(td.score_hi);
            if (td.depth >= empties) {
                if (td.score_lo >= beta) return td.score_lo;
                if (td.score_hi <= alpha) return td.score_hi;
                if (td.score_lo == td.score_hi) return td.score_lo;
                if constexpr (!IsNWS) {
                    if (td.score_lo > alpha) alpha = td.score_lo;
                    if (td.score_hi < beta) beta = td.score_hi;
                    if (alpha >= beta) return td.score_lo;
                }
            }
        } else if (!td.is_exact && td.score_hi < SCORE_INF) {
            tt_upper = floor_div128(static_cast<int>(td.score_hi)) + 6;
        }
    }

    uint64_t moves = (pre_moves != ~0ULL) ? pre_moves : bb::get_moves(P, O);
    if (moves == 0ULL) {
        const uint64_t opp_moves = bb::get_moves(O, P);
        if (opp_moves == 0ULL) {
            return final_disc_diff(P, O);
        }
        int sc;
        if constexpr (HasMo3) {
            sc = solve_endgame_tt_abort_impl<SingleThread, true, IsNWS>(
                O, P, -beta, -alpha, parity, empties, tt, gen, nodes, abort, tid, local_tt, mo_eval, opp_moves,
                eval::EndgameMoEval::invert_v3(mo_st), 0ULL
            );
        } else {
            sc = solve_endgame_tt_abort_impl<SingleThread, false, IsNWS>(
                O, P, -beta, -alpha, parity, empties, tt, gen, nodes, abort, tid, local_tt, mo_eval, opp_moves,
                eval::EndgameMoEval::MoState3{}, 0ULL
            );
        }
        if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
        return -sc;
    }

    const bool is_forced = ((moves & (moves - 1)) == 0ULL);
    const int a0 = alpha;
    const int b0 = beta;
    int best = -65;
    uint8_t best_sq = MOVE_NONE;
    bool aborted = false;
    bool searched_any = false;
    const int child_emp = empties - 1;

    auto prefetch_child = [&](uint64_t c_key) noexcept {
        if (local_tt != nullptr && child_emp >= kLocalTTMinEmpties && child_emp <= kLocalTTMaxEmpties) {
            local_tt->prefetch(c_key, child_emp);
        } else if (child_emp >= kMinGlobal) {
            tt.prefetch(c_key);
        }
    };

    auto store_here = [&](int lo_v, int hi_v, uint8_t mv) noexcept {
        if (is_forced) return;
        const int16_t s_lo = (lo_v > -65) ? static_cast<int16_t>(lo_v) : static_cast<int16_t>(-SCORE_INF);
        const int16_t s_hi = (hi_v < 65)  ? static_cast<int16_t>(hi_v) : static_cast<int16_t>(SCORE_INF);
        const uint8_t cost = encode_tt_cost(nodes - nodes_before);
        if constexpr (SingleThread) {
            tt.store_st(key, static_cast<uint8_t>(empties), true, 0, s_lo, s_hi, mv, gen, cost);
        } else {
            tt.store(key, static_cast<uint8_t>(empties), true, 0, s_lo, s_hi, mv, gen, cost);
        }
    };

    eval::EndgameMoEval::MoState3 inv_st{};
    bool has_inv = false;
    [[maybe_unused]] auto get_inv = [&]() noexcept -> const eval::EndgameMoEval::MoState3& {
        if (!has_inv) {
            inv_st = eval::EndgameMoEval::invert_v3(mo_st);
            has_inv = true;
        }
        return inv_st;
    };

    auto try_child = [&](int sq, uint64_t cP, uint64_t cO, uint64_t c_moves = ~0ULL, bool do_prefetch = false,
                         const eval::EndgameMoEval::MoState3* pre_child_mo = nullptr,
                         uint64_t c_key = 0ULL) __attribute__((always_inline)) -> bool {
        if (cP == 0ULL) {
            searched_any = true;
            best = 64;
            best_sq = static_cast<uint8_t>(sq);
            return (64 >= beta);
        }
        if (c_key == 0ULL && do_prefetch && child_emp >= kLocalTTMinEmpties) {
            c_key = hash_board(cP, cO);
            prefetch_child(c_key);
        }
        const uint8_t c_par = static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]);

        eval::EndgameMoEval::MoState3 local_cmo{};
        const eval::EndgameMoEval::MoState3* cmo_ptr = pre_child_mo;
        if constexpr (HasMo3) {
            if (child_emp >= kMoEvalMinEmpties && cmo_ptr == nullptr) {
                local_cmo = eval::EndgameMoEval::step_from_inv_v3(get_inv(), sq, cP ^ O);
                cmo_ptr = &local_cmo;
            }
        }

        int sc;
        if constexpr (IsNWS) {
            if constexpr (HasMo3) {
                if (child_emp >= kMoEvalMinEmpties) {
                    sc = solve_endgame_tt_abort_impl<SingleThread, true, true>(
                        cP, cO, -alpha - 1, -alpha, c_par,
                        child_emp, tt, gen, nodes, abort, tid, local_tt, mo_eval, c_moves, *cmo_ptr, c_key
                    );
                } else {
                    sc = solve_endgame_tt_abort_impl<SingleThread, false, true>(
                        cP, cO, -alpha - 1, -alpha, c_par,
                        child_emp, tt, gen, nodes, abort, tid, local_tt, mo_eval, c_moves,
                        eval::EndgameMoEval::MoState3{}, c_key
                    );
                }
            } else {
                sc = solve_endgame_tt_abort_impl<SingleThread, false, true>(
                    cP, cO, -alpha - 1, -alpha, c_par,
                    child_emp, tt, gen, nodes, abort, tid, local_tt, mo_eval, c_moves,
                    eval::EndgameMoEval::MoState3{}, c_key
                );
            }
        } else {
            auto call_child = [&](int c_alpha, int c_beta, bool use_nws,
                                  const eval::EndgameMoEval::MoState3* pmo) noexcept -> int {
                if constexpr (HasMo3) {
                    if (child_emp >= kMoEvalMinEmpties) {
                        if (use_nws) {
                            return solve_endgame_tt_abort_impl<SingleThread, true, true>(
                                cP, cO, c_alpha, c_beta, c_par,
                                child_emp, tt, gen, nodes, abort, tid, local_tt, mo_eval, c_moves, *pmo, c_key
                            );
                        } else {
                            return solve_endgame_tt_abort_impl<SingleThread, true, false>(
                                cP, cO, c_alpha, c_beta, c_par,
                                child_emp, tt, gen, nodes, abort, tid, local_tt, mo_eval, c_moves, *pmo, c_key
                            );
                        }
                    }
                }
                if (use_nws) {
                    return solve_endgame_tt_abort_impl<SingleThread, false, true>(
                        cP, cO, c_alpha, c_beta, c_par,
                        child_emp, tt, gen, nodes, abort, tid, local_tt, mo_eval, c_moves,
                        eval::EndgameMoEval::MoState3{}, c_key
                    );
                } else {
                    return solve_endgame_tt_abort_impl<SingleThread, false, false>(
                        cP, cO, c_alpha, c_beta, c_par,
                        child_emp, tt, gen, nodes, abort, tid, local_tt, mo_eval, c_moves,
                        eval::EndgameMoEval::MoState3{}, c_key
                    );
                }
            };
            if (alpha + 1 >= beta) {
                sc = call_child(-alpha - 1, -alpha, true, cmo_ptr);
            } else if (!searched_any) {
                sc = call_child(-beta, -alpha, false, cmo_ptr);
            } else {
                sc = call_child(-alpha - 1, -alpha, true, cmo_ptr);
                if (std::abs(sc) < SCORE_ABORT && -sc > alpha && -sc < beta) {
                    sc = call_child(-beta, -alpha, false, cmo_ptr);
                }
            }
        }
        searched_any = true;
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
        uint64_t fl = bb::calc_flip_unchecked(P, O, sq);
        return try_child(sq, O ^ fl, P ^ fl ^ (1ULL << sq), ~0ULL, true);
    };

    bool cutoff = false;
    if (tt_m1_trusted && tt_m1 < 64 && ((moves >> tt_m1) & 1ULL)) {
        moves &= ~(1ULL << tt_m1);
        cutoff = try_move(tt_m1);
        if (aborted) return SCORE_ABORT;
    }
    if (!cutoff && tt_m1_trusted && tt_m2 < 64 && tt_m2 != tt_m1 && ((moves >> tt_m2) & 1ULL)) {
        moves &= ~(1ULL << tt_m2);
        cutoff = try_move(tt_m2);
        if (aborted) return SCORE_ABORT;
    }

    if (!cutoff && moves != 0ULL) {
        if ((moves & (moves - 1)) == 0ULL) {
            try_move(bb::ctz(moves));
            if (aborted) return SCORE_ABORT;
        } else {
            EndgameMoveEntry list[MAX_MOVES];
            int n = 0;

            const bb::FastFlipContext fctx(P, O);
            uint64_t m = moves;
            while (m) {
                int sq = bb::ctz(m);
                m &= (m - 1);
                uint64_t fl = fctx.calc_flip_unchecked(sq);
                uint64_t cP = O ^ fl;
                if (cP == 0ULL) {
                    searched_any = true;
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
                if (empties >= kEtcMinEmpties) {
                    c_key = hash_board(cP, cO);
                    prefetch_child(c_key);
                }
                list[n++] = EndgameMoveEntry{cP, cO, ~0ULL, ~0ULL, c_key, 0, 0, static_cast<uint8_t>(sq)};
            }

            if (empties >= kEtcMinEmpties) {
                for (int i = 0; i < n; ++i) {
                    if (child_emp < kMinGlobal) {
                        if (local_tt != nullptr) {
                            int l_lo = -65, l_hi = 65;
                            uint8_t dm1 = MOVE_NONE, dm2 = MOVE_NONE;
                            if (local_tt->probe_7_10(list[i].key, child_emp, l_lo, l_hi, dm1, dm2)) {
                                if (l_hi < 65) {
                                    const int lb = -l_hi;
                                    if (lb >= beta) {
                                        store_here(lb, 65, list[i].sq);
                                        return lb;
                                    }
                                    list[i].etc_bonus = std::max(list[i].etc_bonus, 64 - l_hi);
                                }
                                if (l_lo > -65) {
                                    const int ub = -l_lo;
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
                        continue;
                    }
                    TTData c_td{};
                    const bool c_hit = SingleThread ? tt.probe_st(list[i].key, c_td) : tt.probe(list[i].key, c_td);
                    if (c_hit) {
                        if (c_td.is_exact && c_td.mpc_level == 0 && c_td.depth >= child_emp) {
                            const int c_lo = (c_td.score_lo >= -64) ? static_cast<int>(c_td.score_lo) : -65;
                            const int c_hi = (c_td.score_hi <= 64)  ? static_cast<int>(c_td.score_hi) : 65;
                            if (c_hi <= 64) {
                                const int lb = -c_hi;
                                if (lb >= beta) {
                                    store_here(lb, 65, list[i].sq);
                                    return lb;
                                }
                                list[i].etc_bonus = std::max(list[i].etc_bonus, 64 - c_hi);
                            }
                            if (c_lo >= -64) {
                                const int ub = -c_lo;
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
                        } else if (!c_td.is_exact && empties >= 16) {
                            if (c_td.score_hi < SCORE_INF) {
                                const int p_lo = floor_div128(-static_cast<int>(c_td.score_hi));
                                if (p_lo >= alpha) {
                                    list[i].etc_bonus += 32 + std::clamp(p_lo - alpha, 0, 16);
                                }
                            }
                            if (c_td.score_lo > -SCORE_INF) {
                                const int p_hi = ceil_div128(-static_cast<int>(c_td.score_lo));
                                if (p_hi <= alpha) {
                                    list[i].etc_bonus -= 48;
                                }
                            }
                        }
                    }
                }

                // Edax child stability beta-cutoff when alpha <= -STABILITY_THRESHOLD[empties] (after ETC pruning)
                if (n > 0 && -alpha >= STABILITY_THRESHOLD[empties]) {
                    for (int i = 0; i < n; ++i) {
                        if ((list[i].cO & kCornerMask) != 0ULL) {
                            if (2 * bb::popcount(list[i].cO) - 64 < beta) continue;
                            const uint64_t s_edge = seed_edge_runs_zero_lut(list[i].cO, 0ULL, 0ULL);
                            const int lower_e = 2 * bb::popcount(s_edge) - 64;
                            if (lower_e >= beta) {
                                store_here(lower_e, 65, list[i].sq);
                                return lower_e;
                            }
                            const uint64_t occ_c = list[i].cP | list[i].cO;
                            const uint64_t s_full = get_stable_discs_seeded(
                                list[i].cO, compute_full_lines(occ_c), s_edge, list[i].cP, kUseEdgeStabilityLut10Plus);
                            if (s_full == s_edge) continue;
                            const int lower = 2 * bb::popcount(s_full) - 64;
                            if (lower >= beta) {
                                store_here(lower, 65, list[i].sq);
                                return lower;
                            }
                        }
                    }
                }
            }

            // Post-ETC priority: untrusted tt_m1 (if not tried pre-ETC), then tt_m2
            auto try_list_move = [&](uint8_t target_sq) -> bool {
                if (target_sq >= 64) return false;
                for (int i = 0; i < n; ++i) {
                    if (list[i].sq == target_sq) {
                        const auto e = list[i];
                        list[i] = list[--n];
                        cutoff = try_child(e.sq, e.cP, e.cO, e.opp_moves, false, nullptr, e.key);
                        return true;
                    }
                }
                return false;
            };
            if (!tt_m1_trusted && try_list_move(tt_m1)) {
                if (aborted) return SCORE_ABORT;
            }
            if (!cutoff && !tt_m1_trusted && try_list_move(tt_m2)) {
                if (aborted) return SCORE_ABORT;
            }

            // Fast 0/1-reply immediate search (saves MO scoring of remaining moves on cutoff)
            if (!cutoff && n > 0) {
                for (int i = 0; i < n; ++i) {
                    uint64_t pbb = ~0ULL;
                    const uint64_t om = bb::get_moves_and_potential(list[i].cP, list[i].cO, pbb);
                    list[i].opp_moves = om;
                    list[i].pot_bb = pbb;
                    if ((om == 0ULL) || (empties <= 18 && (om & (om - 1)) == 0ULL && (om & kCornerMask) == 0ULL)) {
                        const auto e = list[i];
                        list[i] = list[--n];
                        --i;
                        if (try_child(e.sq, e.cP, e.cO, om, false, nullptr, e.key)) {
                            if (aborted) return SCORE_ABORT;
                            cutoff = true;
                            break;
                        }
                    }
                }
            }

            if (!cutoff && n > 0) {
                auto search_ordered = [&](const eval::EndgameMoEval::MoState3* cmo_arr) noexcept -> bool {
                    uint8_t ord[MAX_MOVES];
                    for (int i = 0; i < n; ++i) ord[i] = static_cast<uint8_t>(i);
                    int start_i = 0;
                    if (tid > 0 && n >= 3 && empties >= 14) {
                        const int rot_k = std::min(n, 3);
                        for (int i = 0; i < rot_k; ++i) {
                            int best_idx = i;
                            int best_ks = list[ord[i]].key_score;
                            for (int j = i + 1; j < n; ++j) {
                                const int ks = list[ord[j]].key_score;
                                if (ks < best_ks) {
                                    best_ks = ks;
                                    best_idx = j;
                                }
                            }
                            if (best_idx != i) std::swap(ord[i], ord[best_idx]);
                        }
                        std::rotate(ord, ord + (tid % rot_k), ord + rot_k);
                        for (int i = 0; i < rot_k; ++i) {
                            const auto& e = list[ord[i]];
                            const eval::EndgameMoEval::MoState3* cmo = (cmo_arr != nullptr) ? &cmo_arr[ord[i]] : nullptr;
                            if (try_child(e.sq, e.cP, e.cO, e.opp_moves, false, cmo, e.key)) {
                                return aborted;
                            }
                        }
                        start_i = rot_k;
                    }
                    for (int i = start_i; i < n; ++i) {
                        int best_idx = i;
                        int best_ks = list[ord[i]].key_score;
                        for (int j = i + 1; j < n; ++j) {
                            const int ks = list[ord[j]].key_score;
                            if (ks < best_ks) {
                                best_ks = ks;
                                best_idx = j;
                            }
                        }
                        if (best_idx != i) {
                            std::swap(ord[i], ord[best_idx]);
                        }
                        const auto& e = list[ord[i]];
                        const eval::EndgameMoEval::MoState3* cmo = (cmo_arr != nullptr) ? &cmo_arr[ord[i]] : nullptr;
                        if (try_child(e.sq, e.cP, e.cO, e.opp_moves, false, cmo, e.key)) {
                            if (aborted) return true;
                            break;
                        }
                    }
                    return false;
                };
                if constexpr (HasMo3) {
                    eval::EndgameMoEval::MoState3 child_mo[MAX_MOVES];
                    eval::EndgameMoEval::MoState3* cmo_out = (child_emp >= kMoEvalMinEmpties) ? child_mo : nullptr;
                    score_endgame_moves_abort(list, n, P, O, alpha, tt_upper, parity, empties, nodes, tid, mo_eval,
                                              &get_inv(), cmo_out, local_tt);
                    if (search_ordered(cmo_out)) return SCORE_ABORT;
                } else {
                    score_endgame_moves_abort(list, n, P, O, alpha, tt_upper, parity, empties, nodes, tid, mo_eval,
                                              nullptr, nullptr, local_tt);
                    if (search_ordered(nullptr)) return SCORE_ABORT;
                }
            }
        }
    }

    if (aborted) return SCORE_ABORT;

    if (best >= b0 && !is_forced && local_tt != nullptr && best_sq < 64) {
        local_tt->record_killer(empties, best_sq);
    }
    store_here((best > a0) ? best : -65, (best < b0) ? best : 65, best_sq);
    return best;
}

template <bool SingleThread = false>
inline int solve_endgame_tt_abort(uint64_t P, uint64_t O, int alpha, int beta,
                                  uint8_t parity, int empties,
                                  TranspositionTable& tt, uint8_t gen,
                                  uint64_t& nodes, const AbortGuard& abort,
                                  int tid = 0,
                                  LocalEndgameTT* local_tt = nullptr,
                                  const eval::EndgameMoEval* mo_eval = nullptr,
                                  uint64_t pre_moves = ~0ULL) noexcept {
    const bool is_nws = (beta == alpha + 1);
    if (empties >= kMoEvalMinEmpties && mo_eval != nullptr && mo_eval->is_v3()) {
        const auto mo_st = eval::EndgameMoEval::init_state_v3(P, O);
        return is_nws
            ? solve_endgame_tt_abort_impl<SingleThread, true, true>(
                  P, O, alpha, beta, parity, empties, tt, gen, nodes, abort, tid, local_tt, mo_eval, pre_moves, mo_st
              )
            : solve_endgame_tt_abort_impl<SingleThread, true, false>(
                  P, O, alpha, beta, parity, empties, tt, gen, nodes, abort, tid, local_tt, mo_eval, pre_moves, mo_st
              );
    }
    return is_nws
        ? solve_endgame_tt_abort_impl<SingleThread, false, true>(
              P, O, alpha, beta, parity, empties, tt, gen, nodes, abort, tid, local_tt, mo_eval, pre_moves,
              eval::EndgameMoEval::MoState3{}
          )
        : solve_endgame_tt_abort_impl<SingleThread, false, false>(
              P, O, alpha, beta, parity, empties, tt, gen, nodes, abort, tid, local_tt, mo_eval, pre_moves,
              eval::EndgameMoEval::MoState3{}
          );
}

template <bool SingleThread = false>
inline int solve_endgame_root_window_abort(uint64_t P, uint64_t O, int alpha, int beta,
                                           uint8_t parity, int empties,
                                           TranspositionTable& tt, uint8_t gen,
                                           int& out_best_move, uint64_t& nodes,
                                           const AbortGuard& abort, int tid = 0,
                                           LocalEndgameTT* local_tt = nullptr,
                                           const eval::EndgameMoEval* mo_eval = nullptr) noexcept {
    if (abort.check(nodes)) return SCORE_ABORT;
    const uint64_t nodes_before = nodes;
    ++nodes;
    uint64_t moves = bb::get_moves(P, O);
    const bool is_forced = ((moves & (moves - 1)) == 0ULL);
    const uint64_t key = hash_board(P, O);
    constexpr int kMinGlobal = SingleThread ? kGlobalTTMinEmptiesST : kGlobalTTMinEmpties;
    const int tt_floor = (local_tt != nullptr && kLocalTTMinEmpties < kMinGlobal)
        ? kLocalTTMinEmpties
        : kMinGlobal;
    const bool use_local = (local_tt != nullptr && empties >= kLocalTTMinEmpties && empties <= kLocalTTMaxEmpties);
    uint8_t tt_m1 = MOVE_NONE;
    uint8_t tt_m2 = MOVE_NONE;
    int tt_upper  = SCORE_INF;
    if (use_local) {
        int l_lo = -65, l_hi = 65;
        (void)local_tt->probe(key, empties, l_lo, l_hi, tt_m1);
    } else if (empties >= kMinGlobal) {
        TTData td{};
        const bool tt_hit = SingleThread ? tt.probe_st(key, td) : tt.probe(key, td);
        if (tt_hit) {
            tt_m1 = td.best_move;
            tt_m2 = td.second_move;
            if (td.is_exact && td.score_hi < SCORE_INF) tt_upper = static_cast<int>(td.score_hi);
            else if (!td.is_exact && td.score_hi < SCORE_INF) tt_upper = floor_div128(static_cast<int>(td.score_hi));
        }
    }

    const int a0 = alpha;
    const int b0 = beta;
    int best = -65;
    uint8_t best_sq = MOVE_NONE;
    bool aborted = false;
    const int child_emp = empties - 1;

    auto prefetch_child = [&](uint64_t c_key) noexcept {
        if (local_tt != nullptr && child_emp >= kLocalTTMinEmpties && child_emp <= kLocalTTMaxEmpties) {
            local_tt->prefetch(c_key, child_emp);
        } else if (child_emp >= kMinGlobal) {
            tt.prefetch(c_key);
        }
    };

    auto store_here = [&](int lo_v, int hi_v, uint8_t mv) noexcept {
        if (is_forced || empties < tt_floor) return;
        if (use_local) {
            local_tt->store(key, empties, lo_v, hi_v, mv);
        } else {
            const int16_t s_lo = (lo_v > -65) ? static_cast<int16_t>(lo_v) : static_cast<int16_t>(-SCORE_INF);
            const int16_t s_hi = (hi_v < 65)  ? static_cast<int16_t>(hi_v) : static_cast<int16_t>(SCORE_INF);
            const uint8_t cost = encode_tt_cost(nodes - nodes_before);
            if constexpr (SingleThread) {
                tt.store_st(key, static_cast<uint8_t>(empties), true, 0, s_lo, s_hi, mv, gen, cost);
            } else {
                tt.store(key, static_cast<uint8_t>(empties), true, 0, s_lo, s_hi, mv, gen, cost);
            }
        }
    };

    const bool root_has_mo3 = (empties >= kMoEvalMinEmpties && mo_eval != nullptr && mo_eval->is_v3());
    eval::EndgameMoEval::MoState3 root_inv_st{};
    if (root_has_mo3) {
        root_inv_st = eval::EndgameMoEval::invert_v3(eval::EndgameMoEval::init_state_v3(P, O));
    }

    bool searched_any = false;
    auto try_child = [&](int sq, uint64_t cP, uint64_t cO, uint64_t c_moves = ~0ULL, bool do_prefetch = false,
                         const eval::EndgameMoEval::MoState3* pre_child_mo = nullptr,
                         uint64_t c_key = 0ULL) -> bool {
        if (cP == 0ULL) {
            searched_any = true;
            best = 64;
            best_sq = static_cast<uint8_t>(sq);
            return (64 >= beta);
        }
        if (c_key == 0ULL && do_prefetch && child_emp >= kLocalTTMinEmpties) {
            c_key = hash_board(cP, cO);
            prefetch_child(c_key);
        }
        const uint8_t c_par = static_cast<uint8_t>(parity ^ QUADRANT_BIT[sq]);
        auto call_child = [&](int c_alpha, int c_beta, bool use_nws,
                              const eval::EndgameMoEval::MoState3* cmo_ptr) noexcept -> int {
            if (root_has_mo3 && child_emp >= kMoEvalMinEmpties) {
                return use_nws
                    ? solve_endgame_tt_abort_impl<SingleThread, true, true>(
                          cP, cO, c_alpha, c_beta, c_par,
                          child_emp, tt, gen, nodes, abort, tid, local_tt, mo_eval, c_moves, *cmo_ptr, c_key
                      )
                    : solve_endgame_tt_abort_impl<SingleThread, true, false>(
                          cP, cO, c_alpha, c_beta, c_par,
                          child_emp, tt, gen, nodes, abort, tid, local_tt, mo_eval, c_moves, *cmo_ptr, c_key
                      );
            }
            return use_nws
                ? solve_endgame_tt_abort_impl<SingleThread, false, true>(
                      cP, cO, c_alpha, c_beta, c_par,
                      child_emp, tt, gen, nodes, abort, tid, local_tt, mo_eval, c_moves,
                      eval::EndgameMoEval::MoState3{}, c_key
                  )
                : solve_endgame_tt_abort_impl<SingleThread, false, false>(
                      cP, cO, c_alpha, c_beta, c_par,
                      child_emp, tt, gen, nodes, abort, tid, local_tt, mo_eval, c_moves,
                      eval::EndgameMoEval::MoState3{}, c_key
                  );
        };

        eval::EndgameMoEval::MoState3 local_cmo{};
        const eval::EndgameMoEval::MoState3* cmo_ptr = pre_child_mo;
        if (root_has_mo3 && child_emp >= kMoEvalMinEmpties && cmo_ptr == nullptr) {
            local_cmo = eval::EndgameMoEval::step_from_inv_v3(root_inv_st, sq, cP ^ O);
            cmo_ptr = &local_cmo;
        }

        int sc;
        if (!searched_any || alpha + 1 >= beta) {
            sc = call_child(-beta, -alpha, (alpha + 1 == beta), cmo_ptr);
        } else {
            sc = call_child(-alpha - 1, -alpha, true, cmo_ptr);
            if (std::abs(sc) < SCORE_ABORT && -sc > alpha && -sc < beta) {
                sc = call_child(-beta, -alpha, false, cmo_ptr);
            }
        }
        searched_any = true;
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
        uint64_t fl = bb::calc_flip_unchecked(P, O, sq);
        return try_child(sq, O ^ fl, P ^ fl ^ (1ULL << sq), ~0ULL, true);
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
            EndgameMoveEntry list[MAX_MOVES];
            int n = 0;

            const bb::FastFlipContext fctx(P, O);
            uint64_t m = moves;
            while (m) {
                int sq = bb::ctz(m);
                m &= (m - 1);
                uint64_t fl = fctx.calc_flip_unchecked(sq);
                uint64_t cP = O ^ fl;
                if (cP == 0ULL) {
                    searched_any = true;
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
                if (empties >= kEtcMinEmpties) {
                    c_key = hash_board(cP, cO);
                    prefetch_child(c_key);
                }
                list[n++] = EndgameMoveEntry{cP, cO, ~0ULL, ~0ULL, c_key, 0, 0, static_cast<uint8_t>(sq)};
            }

            if (empties >= kEtcMinEmpties && child_emp >= kMinGlobal) {
                for (int i = 0; i < n; ++i) {
                    TTData c_td{};
                    const bool c_hit = SingleThread ? tt.probe_st(list[i].key, c_td) : tt.probe(list[i].key, c_td);
                    if (c_hit) {
                        if (c_td.is_exact && c_td.mpc_level == 0 && c_td.depth >= child_emp) {
                            const int c_lo = (c_td.score_lo >= -64) ? static_cast<int>(c_td.score_lo) : -65;
                            const int c_hi = (c_td.score_hi <= 64)  ? static_cast<int>(c_td.score_hi) : 65;
                            if (c_hi <= 64) {
                                const int lb = -c_hi;
                                if (lb >= beta) {
                                    out_best_move = static_cast<int>(list[i].sq);
                                    store_here(lb, 65, list[i].sq);
                                    return lb;
                                }
                                list[i].etc_bonus = std::max(list[i].etc_bonus, 64 - c_hi);
                            }
                            if (c_lo >= -64) {
                                const int ub = -c_lo;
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
                        } else if (!c_td.is_exact && empties >= 16) {
                            if (c_td.score_hi < SCORE_INF) {
                                const int p_lo = floor_div128(-static_cast<int>(c_td.score_hi));
                                if (p_lo >= alpha) {
                                    list[i].etc_bonus += 32 + std::clamp(p_lo - alpha, 0, 16);
                                }
                            }
                            if (c_td.score_lo > -SCORE_INF) {
                                const int p_hi = ceil_div128(-static_cast<int>(c_td.score_lo));
                                if (p_hi <= alpha) {
                                    list[i].etc_bonus -= 48;
                                }
                            }
                        }
                    }
                }
            }

            eval::EndgameMoEval::MoState3 child_mo[MAX_MOVES];
            score_endgame_moves_abort(list, n, P, O, alpha, tt_upper, parity, empties, nodes, tid, mo_eval,
                                      root_has_mo3 ? &root_inv_st : nullptr,
                                      root_has_mo3 ? child_mo : nullptr);

            uint8_t ord[MAX_MOVES];
            for (int i = 0; i < n; ++i) ord[i] = static_cast<uint8_t>(i);
            int start_i = 0;
            bool root_done = false;
            if (tid > 0 && n >= 3 && empties >= 14) {
                const int rot_k = std::min(n, 3);
                for (int i = 0; i < rot_k; ++i) {
                    int best_idx = i;
                    int best_ks = list[ord[i]].key_score;
                    for (int j = i + 1; j < n; ++j) {
                        const int ks = list[ord[j]].key_score;
                        if (ks < best_ks) {
                            best_ks = ks;
                            best_idx = j;
                        }
                    }
                    if (best_idx != i) std::swap(ord[i], ord[best_idx]);
                }
                std::rotate(ord, ord + (tid % rot_k), ord + rot_k);
                for (int i = 0; i < rot_k; ++i) {
                    const auto& e = list[ord[i]];
                    const eval::EndgameMoEval::MoState3* cmo = root_has_mo3 ? &child_mo[ord[i]] : nullptr;
                    if (try_child(e.sq, e.cP, e.cO, e.opp_moves, false, cmo, e.key)) {
                        if (aborted) return SCORE_ABORT;
                        root_done = true;
                        break;
                    }
                }
                start_i = rot_k;
            }
            if (!root_done) {
                for (int i = start_i; i < n; ++i) {
                    int best_idx = i;
                    int best_ks = list[ord[i]].key_score;
                    for (int j = i + 1; j < n; ++j) {
                        const int ks = list[ord[j]].key_score;
                        if (ks < best_ks) {
                            best_ks = ks;
                            best_idx = j;
                        }
                    }
                    if (best_idx != i) {
                        std::swap(ord[i], ord[best_idx]);
                    }
                    const auto& e = list[ord[i]];
                    const eval::EndgameMoEval::MoState3* cmo = root_has_mo3 ? &child_mo[ord[i]] : nullptr;
                    if (try_child(e.sq, e.cP, e.cO, e.opp_moves, false, cmo, e.key)) {
                        if (aborted) return SCORE_ABORT;
                        break;
                    }
                }
            }
        }
    }

    if (aborted) return SCORE_ABORT;

    out_best_move = static_cast<int>(best_sq);
    store_here((best > a0) ? best : -65, (best < b0) ? best : 65, best_sq);
    return best;
}

// Shallow non-exact warmup to seed TT move ordering (mpc_level=5, is_exact=false only).
template <bool SingleThread = true>
inline int warmup_endgame_tt(uint64_t P, uint64_t O, int depth, int alpha, int beta,
                             int empties, TranspositionTable& tt, uint8_t gen,
                             uint64_t& nodes, const eval::EndgameMoEval* mo_eval,
                             int pc_level = 0, float pc_t = 1.35f) noexcept {
    const uint64_t nodes_before = nodes;
    ++nodes;
    if (empties == 0) {
        return final_disc_diff(P, O) * SCORE_UNIT;
    }
    uint64_t moves = bb::get_moves(P, O);
    if (moves == 0ULL) {
        if (bb::get_moves(O, P) == 0ULL) {
            return final_disc_diff(P, O) * SCORE_UNIT;
        }
        return -warmup_endgame_tt<SingleThread>(
            O, P, depth, -beta, -alpha, empties, tt, gen, nodes, mo_eval, pc_level, pc_t
        );
    }
    if (depth <= 0) {
        int sc = (mo_eval != nullptr) ? mo_eval->evaluate(P, O, empties)
                                      : (fast_order_eval(P, O) * 8);
        return std::clamp(sc, -SCORE_MAX, SCORE_MAX);
    }

    // Fast 1-ply leaf loop using 2-Q MoState3 (v3) or 0-unmake D1State (v2)
    if (depth == 1 && empties > 1 && mo_eval != nullptr && mo_eval->is_v3()) {
        const auto inv_st = eval::EndgameMoEval::invert_v3(eval::EndgameMoEval::init_state_v3(P, O));
        const int8_t* mo_w = mo_eval->stage_weights_v3(empties - 1);
        const int32_t mo_b = mo_eval->stage_bias_v3(empties - 1);
        int best1 = -SCORE_INF;
        uint64_t m = moves;
        while (m) {
            const int sq = bb::ctz(m);
            m &= (m - 1);
            const uint64_t fl = bb::calc_flip_unchecked(P, O, sq);
            const uint64_t cP = O ^ fl;
            ++nodes;
            const int sc = (cP == 0ULL)
                ? SCORE_MAX
                : -eval::EndgameMoEval::step_and_eval_v3(inv_st, sq, fl, mo_w, mo_b);
            if (sc > best1) {
                best1 = sc;
                if (best1 >= beta) break;
            }
        }
        return std::clamp(best1, -SCORE_MAX, SCORE_MAX);
    }
    if (depth == 1 && empties > 1 && mo_eval != nullptr && mo_eval->is_v2()) {
        eval::EndgameMoEval::D1State w_st{};
        eval::EndgameMoEval::prepare_d1_state(P, O, w_st);
        int best1 = -SCORE_INF;
        uint64_t m = moves;
        while (m) {
            const int sq = bb::ctz(m);
            m &= (m - 1);
            const uint64_t fl = bb::calc_flip_unchecked(P, O, sq);
            const uint64_t cP = O ^ fl;
            ++nodes;
            const int sc = (cP == 0ULL)
                ? SCORE_MAX
                : -mo_eval->evaluate_d1_child(w_st, sq, fl, empties - 1);
            if (sc > best1) {
                best1 = sc;
                if (best1 >= beta) break;
            }
        }
        return std::clamp(best1, -SCORE_MAX, SCORE_MAX);
    }

    const uint64_t key = hash_board(P, O);
    tt.prefetch(key);
    uint8_t tt_m1 = MOVE_NONE;
    uint8_t tt_m2 = MOVE_NONE;
    TTData td{};
    const bool tt_hit = SingleThread ? tt.probe_st(key, td) : tt.probe(key, td);
    if (tt_hit) {
        tt_m1 = td.best_move;
        tt_m2 = td.second_move;
        if (!td.is_exact && td.mpc_level == 5 && td.depth >= depth) {
            if (td.score_lo >= beta) return td.score_lo;
            if (td.score_hi <= alpha) return td.score_hi;
            if (td.score_lo == td.score_hi) return td.score_lo;
            if (td.score_lo > alpha) alpha = td.score_lo;
            if (td.score_hi < beta) beta = td.score_hi;
            if (alpha >= beta) return td.score_lo;
        }
    }

    if (mo_eval != nullptr && beta == alpha + 1 && depth >= 6 && pc_level < 2 && pc_t > 0.0f) {
        const int d_s = 2 * (depth / 4) + (depth & 1);
        const double sigma_d = 2.0 + 0.32 * static_cast<double>(depth - d_s);
        const int pc_err = static_cast<int>(std::lround(pc_t * sigma_d * SCORE_UNIT));
        const int ev0 = mo_eval->evaluate(P, O, empties);
        const int ev_err = static_cast<int>(std::lround(pc_t * (4.5 + 0.25 * depth) * SCORE_UNIT));

        const int p_beta = beta + pc_err;
        if (ev0 >= beta - ev_err && p_beta < SCORE_MAX) {
            const int sc = warmup_endgame_tt<SingleThread>(
                P, O, d_s, p_beta - 1, p_beta, empties, tt, gen, nodes, mo_eval, pc_level + 1, pc_t
            );
            if (sc >= p_beta) {
                return beta;
            }
        }
        const int p_alpha = alpha - pc_err;
        if (ev0 < alpha + ev_err && p_alpha > -SCORE_MAX) {
            const int sc = warmup_endgame_tt<SingleThread>(
                P, O, d_s, p_alpha, p_alpha + 1, empties, tt, gen, nodes, mo_eval, pc_level + 1, pc_t
            );
            if (sc <= p_alpha) {
                return alpha;
            }
        }
    }

    const int a0 = alpha;
    const int b0 = beta;
    int best = -SCORE_INF;
    uint8_t best_sq = MOVE_NONE;
    int searched = 0;

    auto run_sq = [&](int sq) -> bool {
        uint64_t fl = bb::calc_flip_unchecked(P, O, sq);
        uint64_t cP = O ^ fl;
        int sc;
        if (cP == 0ULL) {
            sc = SCORE_MAX;
        } else {
            uint64_t cO = P ^ fl ^ (1ULL << sq);
            if (searched == 0) {
                sc = -warmup_endgame_tt<SingleThread>(
                    cP, cO, depth - 1, -beta, -alpha, empties - 1, tt, gen, nodes, mo_eval, pc_level, pc_t
                );
            } else {
                sc = -warmup_endgame_tt<SingleThread>(
                    cP, cO, depth - 1, -alpha - 1, -alpha, empties - 1, tt, gen, nodes, mo_eval, pc_level, pc_t
                );
                if (sc > alpha && sc < beta) {
                    sc = -warmup_endgame_tt<SingleThread>(
                        cP, cO, depth - 1, -beta, -alpha, empties - 1, tt, gen, nodes, mo_eval, pc_level, pc_t
                    );
                }
            }
        }
        ++searched;
        if (sc > best) {
            best = sc;
            best_sq = static_cast<uint8_t>(sq);
            if (best > alpha) {
                alpha = best;
                if (alpha >= beta) return true;
            }
        }
        return false;
    };

    bool cut = false;
    if (tt_m1 < 64 && ((moves >> tt_m1) & 1ULL)) {
        moves &= ~(1ULL << tt_m1);
        cut = run_sq(tt_m1);
    }
    if (!cut && tt_m2 < 64 && ((moves >> tt_m2) & 1ULL)) {
        moves &= ~(1ULL << tt_m2);
        cut = run_sq(tt_m2);
    }
    if (!cut && moves != 0ULL) {
        if ((moves & (moves - 1)) == 0ULL) {
            (void)run_sq(bb::ctz(moves));
        } else {
            struct WMove {
                int ord;
                uint8_t sq;
            };
            WMove wlist[MAX_MOVES];
            int wn = 0;
            eval::EndgameMoEval::MoState3 w_inv3{};
            const bool w_v3 = (mo_eval != nullptr && depth >= 2 && mo_eval->is_v3());
            if (w_v3) {
                w_inv3 = eval::EndgameMoEval::invert_v3(eval::EndgameMoEval::init_state_v3(P, O));
            }
            eval::EndgameMoEval::D1State w_st{};
            const bool w_v2 = (!w_v3 && mo_eval != nullptr && depth >= 2 && mo_eval->is_v2());
            if (w_v2) {
                eval::EndgameMoEval::prepare_d1_state(P, O, w_st);
            }
            const int8_t* w_v3_w = w_v3 ? mo_eval->stage_weights_v3(empties - 1) : nullptr;
            const int32_t w_v3_b = w_v3 ? mo_eval->stage_bias_v3(empties - 1) : 0;
            uint64_t m = moves;
            while (m) {
                int sq = bb::ctz(m);
                m &= (m - 1);
                uint64_t fl = bb::calc_flip_unchecked(P, O, sq);
                uint64_t cP = O ^ fl;
                int ord;
                if (cP == 0ULL) {
                    ord = -(1 << 30);
                } else {
                    uint64_t cO = P ^ fl ^ (1ULL << sq);
                    uint64_t om = bb::get_moves(cP, cO);
                    const int opp_mob = bb::popcount(om) + bb::popcount_corners(om);
                    ord = (opp_mob << 15) - EG_SQUARE_VALUE[sq];
                    if (mo_eval != nullptr && depth >= 2) {
                        const int32_t ce = w_v3
                            ? eval::EndgameMoEval::step_and_eval_v3(w_inv3, sq, fl, w_v3_w, w_v3_b)
                            : (w_v2
                                ? mo_eval->evaluate_d1_child(w_st, sq, fl, empties - 1)
                                : mo_eval->evaluate(cP, cO, empties - 1));
                        ord += static_cast<int>(ce) * 128;
                    }
                }
                wlist[wn++] = WMove{ord, static_cast<uint8_t>(sq)};
            }
            for (int i = 0; i < wn; ++i) {
                int bi = i;
                for (int j = i + 1; j < wn; ++j) {
                    if (wlist[j].ord < wlist[bi].ord) bi = j;
                }
                if (bi != i) std::swap(wlist[i], wlist[bi]);
                if (run_sq(wlist[i].sq)) break;
            }
        }
    }

    const int16_t lo16 = (best > a0) ? static_cast<int16_t>(std::clamp(best, -SCORE_MAX, SCORE_MAX))
                                     : static_cast<int16_t>(-SCORE_INF);
    const int16_t hi16 = (best < b0) ? static_cast<int16_t>(std::clamp(best, -SCORE_MAX, SCORE_MAX))
                                     : static_cast<int16_t>(SCORE_INF);
    const uint8_t cost = encode_tt_cost(nodes - nodes_before);
    if constexpr (SingleThread) {
        tt.store_st(key, static_cast<uint8_t>(std::min(depth, 63)), false, 5, lo16, hi16, best_sq, gen, cost);
    } else {
        tt.store(key, static_cast<uint8_t>(std::min(depth, 63)), false, 5, lo16, hi16, best_sq, gen, cost);
    }
    return best;
}

inline void run_endgame_warmup(uint64_t P, uint64_t O, int empties,
                               TranspositionTable& tt, uint8_t gen,
                               uint64_t& nodes, const eval::EndgameMoEval* mo_eval,
                               int& initial_guess) noexcept {
    if (mo_eval == nullptr || empties < 18) return;
    const int max_wd = std::min(empties - 4, kWarmupMaxDepthCap);
    const float pc_t = 1.35f;
    int w_sc = 0;
    for (int wd = 4; wd <= max_wd; wd += 2) {
        if (wd < 8) {
            w_sc = warmup_endgame_tt<true>(
                P, O, wd, -SCORE_INF, SCORE_INF, empties, tt, gen, nodes, mo_eval, 0, pc_t
            );
        } else {
            constexpr int kMargin = 4 * SCORE_UNIT;
            const int wa = std::max(-SCORE_INF, w_sc - kMargin);
            const int wb = std::min(SCORE_INF, w_sc + kMargin);
            int sc = warmup_endgame_tt<true>(
                P, O, wd, wa, wb, empties, tt, gen, nodes, mo_eval, 0, pc_t
            );
            if (sc <= wa && wa > -SCORE_INF) {
                sc = warmup_endgame_tt<true>(
                    P, O, wd, -SCORE_INF, wb, empties, tt, gen, nodes, mo_eval, 0, pc_t
                );
            } else if (sc >= wb && wb < SCORE_INF) {
                sc = warmup_endgame_tt<true>(
                    P, O, wd, wa, SCORE_INF, empties, tt, gen, nodes, mo_eval, 0, pc_t
                );
            }
            w_sc = sc;
        }
    }
    if (initial_guess == 0) {
        const int rounded = static_cast<int>(std::lround(static_cast<double>(w_sc) / SCORE_UNIT));
        initial_guess = std::clamp(rounded, -62, 62);
    }
}

} // namespace detail

// Root NWS (Null-Window Search) endgame driver returning exact disc diff [-64, +64].
inline int solve_endgame_nws(uint64_t P, uint64_t O, TranspositionTable& tt, uint8_t gen,
                             int& best_move, uint64_t& nodes, int initial_guess = 0,
                             const eval::EndgameMoEval* mo_eval = nullptr,
                             bool use_local_tt = true) {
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

    const bool caller_guess = (initial_guess != 0);
    const uint8_t parity = compute_parity(P, O);
    detail::run_endgame_warmup(P, O, empties, tt, gen, nodes, mo_eval, initial_guess);
    LocalEndgameTT* local_tt = nullptr;
    AbortGuard no_abort{nullptr, false, {}, false};
    if (use_local_tt) {
        thread_local std::unique_ptr<LocalEndgameTT> tl_local_tt;
        if (!tl_local_tt) {
            tl_local_tt = std::make_unique<LocalEndgameTT>();
        }
        local_tt = tl_local_tt.get();
    }

    int lo = -64;
    int hi = 64;
    best_move = MOVE_NONE;
    bool have_lo = false;
    bool have_hi = false;

    if (mo_eval != nullptr || use_local_tt) {
        int step = 12;
        const int g = std::clamp((initial_guess + 1) & ~1, -64, 64);
        const int dl = caller_guess ? 4 : ((g >= 0) ? 4 : 8);
        const int dh = caller_guess ? 4 : ((g >= 0) ? 8 : 4);
        int a = std::max(lo, g - dl);
        int b = std::min(hi, g + dh);
        if (b <= a) {
            if (a > lo) a = b - 2;
            else b = a + 2;
        }
        while (lo < hi) {
            int step_move = MOVE_NONE;
            int sc = detail::solve_endgame_root_window_abort<true>(
                P, O, a, b, parity, empties, tt, gen, step_move, nodes,
                no_abort, 0, local_tt, mo_eval);
            if (sc > a && sc < b) {
                best_move = step_move;
                lo = hi = sc;
                break;
            } else if (sc >= b) {
                best_move = step_move;
                int even_sc = (sc & 1) ? (sc + 1) : sc;
                lo = std::min(hi, std::max(lo, std::max(b, even_sc)));
                have_lo = true;
            } else {
                int even_sc = (sc & 1) ? (sc - 1) : sc;
                int hi_bound = (a & 1) ? (a - 1) : a;
                hi = std::max(lo, std::min(hi, std::min(hi_bound, even_sc)));
                have_hi = true;
            }
            if (lo < hi) {
                if (!have_hi) {
                    a = lo;
                    b = std::min(hi, lo + step);
                    step = std::min(step * 2, 32);
                } else if (!have_lo) {
                    b = hi;
                    a = std::max(lo, hi - step);
                    step = std::min(step * 2, 32);
                } else if (hi - lo <= 2) {
                    a = hi - 1;
                    b = hi;
                } else {
                    int mid = lo + (((hi - lo) / 2 + 1) & ~1);
                    mid = std::clamp(mid, lo + 2, hi);
                    a = mid - 1;
                    b = mid;
                }
            }
        }
        if (best_move == MOVE_NONE) {
            best_move = bb::ctz(moves);
        }
        return lo;
    }

    int step = 2;
    int test = std::clamp((initial_guess + 1) & ~1, -62, 64);

    while (lo < hi) {
        int step_move = MOVE_NONE;
        int sc = detail::solve_endgame_root_window(
                  P, O, test - 1, test, parity, empties, tt, gen, step_move, nodes);

        if (sc >= test) {
            best_move = step_move;
            int even_sc = (sc & 1) ? (sc + 1) : sc;
            lo = std::min(hi, std::max(lo, std::max(test, even_sc)));
            have_lo = true;
        } else {
            int even_sc = (sc & 1) ? (sc - 1) : sc;
            hi = std::max(lo, std::min(hi, std::min(test - 2, even_sc)));
            have_hi = true;
        }

        if (lo < hi) {
            if (!have_hi) {
                test = std::min(hi, lo + step);
                step = std::min(step * 2, 32);
            } else if (!have_lo) {
                test = std::max(lo + 2, hi - step + 2);
                step = std::min(step * 2, 32);
            } else {
                int half = (hi - lo) / 2;
                test = lo + ((half + 1) & ~1);
                if (test <= lo) test = lo + 2;
            }
            if ((test & 1) != 0) ++test;
            test = std::clamp(test, lo + 2, hi);
        }
    }

    if (best_move == MOVE_NONE) {
        best_move = bb::ctz(moves);
    }
    return lo;
}

namespace detail {
struct EndgameSmpContext {
    std::mutex mu;
    int n_threads = 0;
    std::unique_ptr<core::LocalTrainerPool> pool;
    std::vector<std::unique_ptr<LocalEndgameTT>> local_tts;

    void ensure_threads(int n, bool need_ltt) {
        if (!pool || n_threads != n) {
            pool = std::make_unique<core::LocalTrainerPool>(n);
            n_threads = n;
        }
        if (static_cast<int>(local_tts.size()) < n) {
            local_tts.resize(static_cast<size_t>(n));
        }
        if (need_ltt) {
            for (int i = 0; i < n; ++i) {
                if (!local_tts[static_cast<size_t>(i)]) {
                    local_tts[static_cast<size_t>(i)] = std::make_unique<LocalEndgameTT>();
                }
            }
        }
    }
};

inline EndgameSmpContext& global_endgame_smp_ctx() {
    static EndgameSmpContext ctx;
    return ctx;
}
} // namespace detail

// Multi-threaded Lazy SMP NWS endgame solver (falls back to single-thread for <= 1).
inline int solve_endgame_nws_smp(uint64_t P, uint64_t O, TranspositionTable& tt, uint8_t gen,
                                 int num_threads, int& best_move, uint64_t& total_nodes,
                                 int initial_guess = 0,
                                 const eval::EndgameMoEval* mo_eval = nullptr,
                                 bool use_local_tt = true) {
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
    const bool caller_guess = (initial_guess != 0);
    const uint8_t parity = compute_parity(P, O);
    detail::run_endgame_warmup(P, O, empties, tt, gen, total_nodes, mo_eval, initial_guess);
    std::vector<uint64_t> helper_nodes(static_cast<size_t>(num_threads - 1), 0ULL);

    auto run_helper = [&](int tid, LocalEndgameTT* h_ltt) {
        AbortGuard h_abort{&stop, false, {}, false};
        uint64_t h_nodes = 0;
        int offset = (tid == 1) ? 2 : ((tid == 2) ? -2 : 4);
        int test = std::clamp((initial_guess + offset + 1) & ~1, -62, 64);
        int h_lo = -64;
        int h_hi = 64;
        bool h_have_lo = false;
        bool h_have_hi = false;
        int h_step = 2;
        while (!stop.load(std::memory_order_relaxed) && h_lo < h_hi) {
            int dummy = MOVE_NONE;
            int sc = detail::solve_endgame_root_window_abort<false>(
                P, O, test - 1, test, parity, empties, tt, gen, dummy, h_nodes, h_abort,
                tid, h_ltt, mo_eval
            );
            if (std::abs(sc) >= SCORE_ABORT || stop.load(std::memory_order_relaxed)) break;
            if (sc >= test) {
                int even_sc = (sc & 1) ? (sc + 1) : sc;
                h_lo = std::min(h_hi, std::max(h_lo, std::max(test, even_sc)));
                h_have_lo = true;
            } else {
                int even_sc = (sc & 1) ? (sc - 1) : sc;
                h_hi = std::max(h_lo, std::min(h_hi, std::min(test - 2, even_sc)));
                h_have_hi = true;
            }
            if (h_lo < h_hi) {
                if (!h_have_hi) {
                    test = std::min(h_hi, h_lo + h_step);
                    h_step = std::min(h_step * 2, 32);
                } else if (!h_have_lo) {
                    test = std::max(h_lo + 2, h_hi - h_step + 2);
                    h_step = std::min(h_step * 2, 32);
                } else {
                    int half = (h_hi - h_lo) / 2;
                    test = h_lo + ((half + 1) & ~1);
                    if (test <= h_lo) test = h_lo + 2;
                }
                if ((test & 1) != 0) ++test;
                test = std::clamp(test, h_lo + 2, h_hi);
            }
        }
        helper_nodes[static_cast<size_t>(tid - 1)] = h_nodes;
    };

    int lo = -64;
    auto run_main = [&](LocalEndgameTT* m_ltt) {
        AbortGuard m_abort{&stop, false, {}, true};
        int hi = 64;
        best_move = MOVE_NONE;
        bool have_lo = false;
        bool have_hi = false;
        int step = 12;
        const int g = std::clamp((initial_guess + 1) & ~1, -64, 64);
        const int dl = caller_guess ? 4 : ((g >= 0) ? 4 : 8);
        const int dh = caller_guess ? 4 : ((g >= 0) ? 8 : 4);
        int a = std::max(lo, g - dl);
        int b = std::min(hi, g + dh);
        if (b <= a) {
            if (a > lo) a = b - 2;
            else b = a + 2;
        }

        while (lo < hi) {
            int step_move = MOVE_NONE;
            int sc = detail::solve_endgame_root_window_abort<false>(
                P, O, a, b, parity, empties, tt, gen, step_move, total_nodes, m_abort,
                0, m_ltt, mo_eval
            );
            if (sc > a && sc < b) {
                best_move = step_move;
                lo = hi = sc;
                break;
            } else if (sc >= b) {
                best_move = step_move;
                int even_sc = (sc & 1) ? (sc + 1) : sc;
                lo = std::min(hi, std::max(lo, std::max(b, even_sc)));
                have_lo = true;
            } else {
                int even_sc = (sc & 1) ? (sc - 1) : sc;
                int hi_bound = (a & 1) ? (a - 1) : a;
                hi = std::max(lo, std::min(hi, std::min(hi_bound, even_sc)));
                have_hi = true;
            }
            if (lo < hi) {
                if (!have_hi) {
                    a = lo;
                    b = std::min(hi, lo + step);
                    step = std::min(step * 2, 32);
                } else if (!have_lo) {
                    b = hi;
                    a = std::max(lo, hi - step);
                    step = std::min(step * 2, 32);
                } else if (hi - lo <= 2) {
                    a = hi - 1;
                    b = hi;
                } else {
                    int mid = lo + (((hi - lo) / 2 + 1) & ~1);
                    mid = std::clamp(mid, lo + 2, hi);
                    a = mid - 1;
                    b = mid;
                }
            }
        }
        stop.store(true, std::memory_order_relaxed);
    };

    auto& ctx = detail::global_endgame_smp_ctx();
    std::unique_lock<std::mutex> ctx_lk(ctx.mu, std::try_to_lock);
    if (ctx_lk.owns_lock()) {
        ctx.ensure_threads(num_threads, use_local_tt);
        ctx.pool->run([&](int tid) {
            LocalEndgameTT* ltt = use_local_tt ? ctx.local_tts[static_cast<size_t>(tid)].get() : nullptr;
            if (tid == 0) {
                run_main(ltt);
            } else {
                run_helper(tid, ltt);
            }
        });
    } else {
        std::vector<std::thread> helpers;
        helpers.reserve(static_cast<size_t>(num_threads - 1));
        for (int tid = 1; tid < num_threads; ++tid) {
            helpers.emplace_back([&, tid]() {
                std::unique_ptr<LocalEndgameTT> h_ltt;
                if (use_local_tt) h_ltt = std::make_unique<LocalEndgameTT>();
                run_helper(tid, h_ltt.get());
            });
        }
        LocalEndgameTT* m_ltt = nullptr;
        if (use_local_tt) {
            thread_local std::unique_ptr<LocalEndgameTT> tl_m_ltt;
            if (!tl_m_ltt) tl_m_ltt = std::make_unique<LocalEndgameTT>();
            m_ltt = tl_m_ltt.get();
        }
        run_main(m_ltt);
        for (auto& th : helpers) th.join();
    }

    for (uint64_t hn : helper_nodes) total_nodes += hn;

    if (best_move == MOVE_NONE) {
        best_move = bb::ctz(moves);
    }
    return lo;
}

} // namespace p2c::search
