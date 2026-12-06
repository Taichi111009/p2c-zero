#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>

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

        assert((P & O) == 0ULL);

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
            assert(fl_s != 0ULL);
            assert(fl_s == fl_a);
#if defined(__ARM_NEON) || defined(__aarch64__)
            assert(fl_s == bb::neon::calc_flip_neon_ks(P, O, sq));
            assert(fl_s == bb::neon::calc_flip_rbit_hq(P, O, sq));
#endif
            tmp &= (tmp - 1);
        }

        int probe_sq = static_cast<int>(rng.next() & 63ULL);
        uint64_t p_s = bb::scalar::calc_flip(P, O, probe_sq);
        uint64_t p_a = bb::calc_flip(P, O, probe_sq);
        assert(p_s == p_a);
#if defined(__ARM_NEON) || defined(__aarch64__)
        assert(p_s == bb::neon::calc_flip_neon_ks(P, O, probe_sq));
        assert(p_s == bb::neon::calc_flip_rbit_hq(P, O, probe_sq));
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
        assert(nodes == kExpected[d - 1]);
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
        assert(FLIP_NEIGHBOR_MASK[sq] == ref);
    }

    SplitMix64 rng(0xE5C01EADULL);
    for (int iter = 0; iter < 50000; ++iter) {
        int pos = iter & 63;
        uint64_t emp_bit = 1ULL << pos;
        uint64_t P = rng.next() & ~emp_bit;
        if ((iter & 7) == 0) {
            // Bias toward fewer flips / double pass cases
            P &= ~(FLIP_NEIGHBOR_MASK[pos]);
        }
        uint64_t O = (~(P | emp_bit));
        int exact = search::solve_minimax_naive(P, O);

        uint64_t n_full = 0ULL;
        int full_sc = search::detail::solve_1_neon(P, -65, pos, n_full);
        assert(n_full == 1ULL);
        assert(full_sc == exact);

        int alpha = -64 + static_cast<int>(rng.next() % 129ULL);
        uint64_t n_nw = 0ULL;
        int nw_sc = search::detail::solve_1_neon(P, alpha, pos, n_nw);
        assert(n_nw == 1ULL);
        if (nw_sc <= alpha) {
            assert(exact <= alpha && exact <= nw_sc);
        } else {
            assert(nw_sc == exact);
        }
    }
    std::printf("[PASS] FLIP_NEIGHBOR_MASK[64] + solve_1_neon 50,000 random 1-empty positions exact match\n");
}

int main() {
    test_simd_1m_parity();
    test_perft_d1_d10();
    test_solve_1_neon_and_flip_neighbor_mask();
    std::printf("All Layer 1 CI checks PASSED!\n");
    return 0;
}
