#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>

#include "test_common.hpp"

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "search/endgame.hpp"

using namespace p2c;

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

// Standard Othello Perft (Mode 1: pass counts as 1 ply)
static uint64_t perft(uint64_t P, uint64_t O, int depth) noexcept {
    if (depth == 0) return 1ULL;
    uint64_t moves = bb::get_moves(P, O);
    if (moves == 0ULL) {
        if (bb::get_moves(O, P) == 0ULL) {
            return 1ULL;
        }
        return perft(O, P, depth - 1);
    }
    if (depth == 1) {
        return static_cast<uint64_t>(bb::popcount(moves));
    }
    uint64_t nodes = 0ULL;
    while (moves) {
        int sq = bb::ctz(moves);
        uint64_t fl = bb::calc_flip(P, O, sq);
        nodes += perft(O ^ fl, P ^ fl ^ (1ULL << sq), depth - 1);
        moves &= (moves - 1);
    }
    return nodes;
}

static void test_simd_1m_parity() {
    constexpr int kNumPositions = 1000000;
    SplitMix64 rng(0x123456789ABCDEF0ULL);

    Board cur = Board::initial();
    int ply = 0;

    for (int i = 0; i < kNumPositions; ++i) {
        uint64_t P = cur.P;
        uint64_t O = cur.O;

        // Every 4th iteration inject a completely arbitrary disjoint bitboard
        // (covers extreme wipeout, sparse, dense, and pass states)
        if ((i & 3) == 3) {
            uint64_t a = rng.next();
            uint64_t b = rng.next();
            P = a & ~b;
            O = b;
            // Occasionally force near-full endgame boards
            if ((i & 31) == 31) {
                uint64_t occ = rng.next() | rng.next() | rng.next();
                uint64_t side = rng.next();
                P = occ & side;
                O = occ & ~side;
            }
        }

        P2C_CHECK((P & O) == 0ULL);

        // 1. Popcount parity
        int pop_s = bb::scalar::popcount(P);
        int pop_a = bb::popcount(P);
        if (pop_s != pop_a) {
            std::fprintf(stderr, "popcount mismatch at i=%d\n", i);
            std::abort();
        }

        // 2. Legal moves parity
        uint64_t mv_s = bb::scalar::get_moves(P, O);
        uint64_t mv_a = bb::get_moves(P, O);
        if (mv_s != mv_a) {
            std::fprintf(stderr, "get_moves mismatch at i=%d P=%016llx O=%016llx\n",
                         i, static_cast<unsigned long long>(P), static_cast<unsigned long long>(O));
            std::abort();
        }

        // 3. calc_flip parity on all legal moves + 1 sampled pseudo-random square
        uint64_t tmp = mv_s;
        while (tmp) {
            int sq = bb::ctz(tmp);
            uint64_t fl_s = bb::scalar::calc_flip(P, O, sq);
            uint64_t fl_a = bb::calc_flip(P, O, sq);
            P2C_CHECK(fl_s != 0ULL);
            P2C_CHECK(fl_s == fl_a);
#if defined(__ARM_NEON) || defined(__aarch64__)
            P2C_CHECK(fl_s == bb::neon::calc_flip_neon_ks(P, O, sq));
            P2C_CHECK(fl_s == bb::neon::calc_flip_rbit_hq(P, O, sq));
#endif
            tmp &= (tmp - 1);
        }

        int probe_sq = static_cast<int>(rng.next() & 63ULL);
        uint64_t p_s = bb::scalar::calc_flip(P, O, probe_sq);
        uint64_t p_a = bb::calc_flip(P, O, probe_sq);
        P2C_CHECK(p_s == p_a);
#if defined(__ARM_NEON) || defined(__aarch64__)
        P2C_CHECK(p_s == bb::neon::calc_flip_neon_ks(P, O, probe_sq));
        P2C_CHECK(p_s == bb::neon::calc_flip_rbit_hq(P, O, probe_sq));
#endif

        // Advance random walk game for realistic board distribution
        if ((i & 3) != 3) {
            uint64_t m = mv_a;
            if (m == 0ULL) {
                if (bb::get_moves(O, P) == 0ULL || ply >= 60) {
                    cur = Board::initial();
                    ply = 0;
                } else {
                    cur = apply_pass(cur);
                    ++ply;
                }
            } else {
                int cnt = bb::popcount(m);
                int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
                for (int k = 0; k < pick; ++k) m &= (m - 1);
                int sq = bb::ctz(m);
                cur = apply_move(cur, sq, bb::calc_flip(cur.P, cur.O, sq));
                ++ply;
            }
        }
    }
    std::printf("[PASS] Layer 1 SIMD vs Scalar 1,000,000 positions exact bit match\n");
}

static void test_perft_d1_d10() {
    constexpr std::array<uint64_t, 10> kExpected = {
        4ULL,
        12ULL,
        56ULL,
        244ULL,
        1396ULL,
        8200ULL,
        55092ULL,
        390216ULL,
        3005288ULL,
        24571284ULL
    };

    const Board start = Board::initial();
    std::printf("--- Perft d1..d10 (Mode 1) ---\n");
    for (int d = 1; d <= 10; ++d) {
        auto t0 = std::chrono::steady_clock::now();
        uint64_t nodes = perft(start.P, start.O, d);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double mnps = (ms > 0.0) ? (static_cast<double>(nodes) / (ms * 1000.0)) : 0.0;
        std::printf("  d=%2d : nodes=%10llu (expected=%10llu)  %8.2f ms  %6.2f MNPS\n",
                    d,
                    static_cast<unsigned long long>(nodes),
                    static_cast<unsigned long long>(kExpected[d - 1]),
                    ms, mnps);
        P2C_CHECK(nodes == kExpected[d - 1]);
    }
    std::printf("[PASS] Perft d1..d10 exact match\n");
}

static void test_solve_1_neon_and_flip_neighbor_mask() {
    for (int sq = 0; sq < 64; ++sq) {
        int r0 = sq >> 3;
        int c0 = sq & 7;
        uint64_t ref = 0ULL;
        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                if (dr == 0 && dc == 0) continue;
                int r2 = r0 + 2 * dr;
                int c2 = c0 + 2 * dc;
                if (r2 >= 0 && r2 < 8 && c2 >= 0 && c2 < 8) {
                    ref |= (1ULL << ((r0 + dr) * 8 + (c0 + dc)));
                }
            }
        }
        P2C_CHECK(FLIP_NEIGHBOR_MASK[sq] == ref);
    }

    SplitMix64 rng(0xE5C01EADULL);
    for (int iter = 0; iter < 50000; ++iter) {
        const int pos = iter & 63;
        const uint64_t emp_bit = 1ULL << pos;
        uint64_t P = rng.next() & ~emp_bit;
        if ((iter & 7) == 0) {
            // Bias toward fewer flips / double pass cases
            P &= ~(FLIP_NEIGHBOR_MASK[pos]);
        } else if ((iter & 7) == 1) {
            // Bias toward opponent pass cases
            P |= FLIP_NEIGHBOR_MASK[pos];
        }
        const uint64_t O = (~(P | emp_bit));
        const int exact = search::solve_minimax_naive(P, O);

        // 1. solve_1_exact must match exact score 100%
        uint64_t n_full = 0ULL;
        const int full_sc = search::detail::solve_1_exact(P, pos, n_full);
        P2C_CHECK(n_full == 1ULL);
        P2C_CHECK(full_sc == exact);

        // 2. solve_1_nws must satisfy strict fail-soft soundness for EVERY alpha in [-64, +64]
        for (int alpha = -64; alpha <= 64; ++alpha) {
            uint64_t n_nw = 0ULL;
            const int nw_sc = search::detail::solve_1_nws(P, alpha, pos, n_nw);
            P2C_CHECK(n_nw == 1ULL);
            if (nw_sc <= alpha) {
                P2C_CHECK(exact <= nw_sc && nw_sc <= alpha);
            } else {
                P2C_CHECK(alpha < nw_sc && nw_sc <= exact);
            }
        }
    }
    std::printf("[PASS] FLIP_NEIGHBOR_MASK[64] + solve_1_exact & solve_1_nws (50k x 129 alphas fail-soft exact)\n");
}


static void test_stability_zero_lut_and_twosided_nws() {
    auto scalar_stable = [](uint64_t C, uint64_t empty) -> uint64_t {
        if (C == 0ULL) return 0ULL;
        const uint64_t occ = ~empty;
        auto line_full = [&](int r, int c, int dr, int dc) -> bool {
            for (int rr = r, cc = c; rr >= 0 && rr < 8 && cc >= 0 && cc < 8; rr += dr, cc += dc) {
                if (((occ >> (rr * 8 + cc)) & 1ULL) == 0ULL) return false;
            }
            for (int rr = r - dr, cc = c - dc; rr >= 0 && rr < 8 && cc >= 0 && cc < 8; rr -= dr, cc -= dc) {
                if (((occ >> (rr * 8 + cc)) & 1ULL) == 0ULL) return false;
            }
            return true;
        };
        uint64_t st = 0ULL;
        bool changed = true;
        while (changed) {
            changed = false;
            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < 8; ++c) {
                    const int sq = r * 8 + c;
                    if (((C >> sq) & 1ULL) == 0ULL || ((st >> sq) & 1ULL) != 0ULL) continue;
                    const int dirs[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};
                    bool all_safe = true;
                    for (int d = 0; d < 4; ++d) {
                        const int dr = dirs[d][0], dc = dirs[d][1];
                        const int r1 = r + dr, c1 = c + dc;
                        const int r2 = r - dr, c2 = c - dc;
                        const bool s1 = (r1 < 0 || r1 >= 8 || c1 < 0 || c1 >= 8) || (((st >> (r1 * 8 + c1)) & 1ULL) != 0ULL);
                        const bool s2 = (r2 < 0 || r2 >= 8 || c2 < 0 || c2 >= 8) || (((st >> (r2 * 8 + c2)) & 1ULL) != 0ULL);
                        if (!(s1 || s2 || line_full(r, c, dr, dc))) {
                            all_safe = false;
                            break;
                        }
                    }
                    if (all_safe) {
                        st |= (1ULL << sq);
                        changed = true;
                    }
                }
            }
        }
        return st;
    };

    SplitMix64 rng(0x13A0000357AB1E11ULL);
    int fail_low_hits = 0;
    int fail_high_hits = 0;
    int wide_fl_hits = 0;
    int wide_fh_hits = 0;
    for (int iter = 0; iter < 10000; ++iter) {
        // Generate boards across varying densities, biasing toward corners/edges and endgames
        uint64_t empty = 0ULL;
        if (iter < 2000) {
            // 4..12 empties endgame boards
            const int emp_cnt = 4 + static_cast<int>(rng.next() % 9ULL);
            while (bb::popcount(empty) < emp_cnt) {
                empty |= (1ULL << (rng.next() & 63ULL));
            }
        } else {
            empty = rng.next() & rng.next();
            if ((iter & 3) == 0) empty &= ~0xFF818181818181FFULL; // full outer edges
        }
        const uint64_t occ = ~empty;
        const uint64_t P = occ & rng.next();
        const uint64_t O = occ & ~P;
        const int empties = bb::popcount(empty);

        const uint64_t st_p = search::get_stable_discs(P, occ);
        const uint64_t st_o = search::get_stable_discs(O, occ);
        const uint64_t ref_p = scalar_stable(P, empty);
        const uint64_t ref_o = scalar_stable(O, empty);

        // Exactness & soundness: zero-LUT pre-seed + 6-mask-removed get_stable_discs matches 4-axis fixed point
        P2C_CHECK((st_p & ~P) == 0ULL);
        P2C_CHECK((st_o & ~O) == 0ULL);
        P2C_CHECK((st_p & ~ref_p) == 0ULL);
        P2C_CHECK((st_o & ~ref_o) == 0ULL);
        P2C_CHECK(st_p == ref_p);
        P2C_CHECK(st_o == ref_o);

        // Phase E21-B: Stage-2 edge LUT enabled for empties >= 10 (superset of zero-LUT, subset of color)
        const auto fl = search::compute_full_lines(occ);
        const bool use_elut = (search::kUseEdgeStabilityLut10Plus && empties >= 10);
        const uint64_t st_eff_p = use_elut
            ? search::get_stable_discs_seeded(P, fl, search::seed_edge_runs_zero_lut(P, 0ULL, 0ULL), O, true)
            : st_p;
        const uint64_t st_eff_o = use_elut
            ? search::get_stable_discs_seeded(O, fl, search::seed_edge_runs_zero_lut(O, 0ULL, 0ULL), P, true)
            : st_o;
        P2C_CHECK((st_eff_p & ~P) == 0ULL);
        P2C_CHECK((st_eff_o & ~O) == 0ULL);
        P2C_CHECK((ref_p & ~st_eff_p) == 0ULL);
        P2C_CHECK((ref_o & ~st_eff_o) == 0ULL);

        // Two-sided stability_cutoff_nws soundness check (respecting empties>=10 Stage-2 edge LUT)
        const int ub_p_eff = 64 - 2 * bb::popcount(st_eff_o);
        const int lb_p_eff = 2 * bb::popcount(st_eff_p) - 64;
        for (int side = 0; side < 2; ++side) {
            const int alpha = (side == 0)
                ? static_cast<int>(rng.next() % 65ULL)       // [0..64] -> exercises Fail-Low side
                : -1 - static_cast<int>(rng.next() % 64ULL); // [-64..-1] -> exercises Fail-High side
            int sc = 0;
            if (search::stability_cutoff_nws(P, O, alpha, empties, sc)) {
                if (sc <= alpha) {
                    P2C_CHECK(ub_p_eff <= sc && sc <= alpha);
                    ++fail_low_hits;
                } else {
                    P2C_CHECK(lb_p_eff >= sc && sc > alpha);
                    ++fail_high_hits;
                }
            }
            const int wide_alpha = (side == 0) ? alpha : -64;
            const int wide_beta  = (side == 0) ? 64 : (alpha + 1);
            int wsc = 0;
            if (search::stability_cutoff(P, O, wide_alpha, wide_beta, empties, wsc)) {
                if (wsc <= wide_alpha) {
                    P2C_CHECK(ub_p_eff <= wsc && wsc <= wide_alpha);
                    ++wide_fl_hits;
                } else {
                    P2C_CHECK(lb_p_eff >= wsc && wsc >= wide_beta);
                    ++wide_fh_hits;
                }
            }
        }

        // Exact minimax verification on small-empty boards (empties == 5 and empties == 10)
        if ((empties == 5 && iter < 500) || (empties == 10 && iter < 200)) {
            const int exact = search::solve_minimax_naive(P, O);
            for (int alpha = -64; alpha <= 64; alpha += 8) {
                int sc = 0;
                if (search::stability_cutoff_nws(P, O, alpha, empties, sc)) {
                    if (sc <= alpha) {
                        P2C_CHECK(exact <= sc && exact <= alpha);
                    } else {
                        P2C_CHECK(exact >= sc && exact > alpha);
                    }
                }
                int wsc = 0;
                if (search::stability_cutoff(P, O, alpha, std::min(64, alpha + 8), empties, wsc)) {
                    if (wsc <= alpha) {
                        P2C_CHECK(exact <= wsc && exact <= alpha);
                    } else {
                        P2C_CHECK(exact >= wsc && wsc >= std::min(64, alpha + 8));
                    }
                }
            }
        }
    }
    P2C_CHECK(fail_low_hits > 0 && fail_high_hits > 0);
    P2C_CHECK(wide_fl_hits > 0 && wide_fh_hits > 0);
    std::printf("[PASS] get_stable_discs (zero-LUT & >=10e edge-LUT) & two-sided stability_cutoff(_nws) exact across 10k boards (FL=%d/%d, FH=%d/%d)\n",
                fail_low_hits, wide_fl_hits, fail_high_hits, wide_fh_hits);
}

int main() {
    test_simd_1m_parity();
    test_perft_d1_d10();
    test_solve_1_neon_and_flip_neighbor_mask();
    test_stability_zero_lut_and_twosided_nws();
    std::printf("All Layer 1 CI checks PASSED!\n");
    return 0;
}
