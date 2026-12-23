#include "test_common.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/types.hpp"
#include "search/endgame.hpp"
#include "search/mpc.hpp"
#include "search/stability.hpp"

using namespace p2c;

static void test_div128() {
    // Explicit critical boundary cases
    P2C_CHECK(floor_div128(-1) == -1);
    P2C_CHECK(ceil_div128(0) == 0);
    P2C_CHECK(floor_div128(-1) < ceil_div128(0));

    P2C_CHECK(floor_div128(-128) == -1);
    P2C_CHECK(ceil_div128(-128) == -1);
    P2C_CHECK(floor_div128(-129) == -2);
    P2C_CHECK(ceil_div128(-129) == -1);

    P2C_CHECK(floor_div128(0) == 0);
    P2C_CHECK(ceil_div128(1) == 1);
    P2C_CHECK(floor_div128(127) == 0);
    P2C_CHECK(ceil_div128(127) == 1);
    P2C_CHECK(floor_div128(128) == 1);
    P2C_CHECK(ceil_div128(128) == 1);
    P2C_CHECK(floor_div128(129) == 1);
    P2C_CHECK(ceil_div128(129) == 2);

    P2C_CHECK(floor_div128(-SCORE_MAX) == -64);
    P2C_CHECK(ceil_div128(SCORE_MAX) == 64);

    // Exhaustive check across [-20000, +20000]
    for (int x = -20000; x <= 20000; ++x) {
        int fl = floor_div128(x);
        int ce = ceil_div128(x);
        P2C_CHECK(fl * 128 <= x);
        P2C_CHECK((fl + 1) * 128 > x);
        P2C_CHECK(ce * 128 >= x);
        P2C_CHECK((ce - 1) * 128 < x);
        if (x < 20000) {
            // Non-degenerate window preservation for any alpha < beta
            P2C_CHECK(floor_div128(x) < ceil_div128(x + 1));
        }
    }
    std::printf("[PASS] floor_div128 / ceil_div128 exhaustive [-20000, +20000]\n");
}

static void test_final_disc_diff() {
    // Exhaustive test over all valid (p, o) counts: 0 <= p + o <= 64
    for (int p = 0; p <= 64; ++p) {
        for (int o = 0; o <= 64 - p; ++o) {
            uint64_t P = (p == 64) ? ~0ULL : ((p == 0) ? 0ULL : ((1ULL << p) - 1ULL));
            uint64_t O = (o == 64) ? ~0ULL : ((o == 0) ? 0ULL : (((1ULL << o) - 1ULL) << p));
            P2C_CHECK((P & O) == 0ULL);

            int d = final_disc_diff(P, O);
            int d_rev = final_disc_diff(O, P);
            int empties = 64 - p - o;

            // Antisymmetry
            P2C_CHECK(d == -d_rev);
            // Always even in standard 8x8 Othello
            P2C_CHECK((d & 1) == 0);
            // Range [-64, +64]
            P2C_CHECK(d >= -64 && d <= 64);
            // Official WOF rule
            if (p > o) {
                P2C_CHECK(d == (p - o) + empties);
            } else if (p < o) {
                P2C_CHECK(d == (p - o) - empties);
            } else {
                P2C_CHECK(d == 0);
            }
        }
    }
    std::printf("[PASS] final_disc_diff exhaustive all (p, o) counts\n");
}

static void test_pass_and_terminal_signs() {
    // 1. Single-pass endgame position (2 empties left):
    // Player X has 0 moves, Opponent O has legal moves.
    // Construct: 62 discs on board, empty at h7 (54) and h8 (63).
    // Row 7 (bits 56..63): X at 56..61, O at 62 (g8), empty at 63 (h8).
    // Row 6 (bits 48..55): all X at 48..53, O at 55? Let's place empty at 54 (g7) and 63 (h8).
    // To force X to have NO moves into 54 or 63, while O CAN move:
    // Surround 54 and 63 with X on adjacent squares except along one line where O can flip X!
    // Even simpler:
    // Board: almost all X, except:
    // bit 63 (h8) = empty, bit 62 (g8) = X, bit 61 (f8) = O.
    // bit 54 (g7) = empty, bit 55 (h7) = X, bit 46 (g6) = X, bit 47 (h6) = X, bit 53 (f7) = X, bit 45 (f6) = X.
    // Wait: at bit 63 (h8): neighbors are g8(62)=X, h7(55)=X, g7(54)=empty.
    // Along row 7: h8(63)=empty, g8(62)=X, f8(61)=O -> O CAN play h8(63) flipping g8(62)! X CANNOT play h8(63)!
    // At g7(54): all neighbors are X or empty -> wait: along row 6 (48..55) or col 6 (6,14..62), if all other squares are X except O at 61(f8) and O at 46(g6)?
    // Wait: if f8(61)=O, then X at g7(54) wouldn't have a move because f8(61) is diag neighbor of g7(54) only if e9? No, (7,5)=61 and (6,6)=54 are diagonal neighbors!
    // If (7,5)=61 is O and (5,7)=47 is X, then X at 54 has NO neighbor O except 61(f8), and beyond 61 is (8,4) off-board!
    // Let's check neighbors of 54 (row 6, col 6):
    // (-1,-1)->(5,5)=45(X), (-1,0)->(5,6)=46(X), (-1,+1)->(5,7)=47(X),
    // (0,-1)->(6,5)=53(X), (0,+1)->(6,7)=55(X),
    // (+1,-1)->(7,5)=61(O) -> next is (8,4) off-board, so X cannot flip 61!
    // (+1,0)->(7,6)=62(X), (+1,+1)->(7,7)=63(empty).
    // So X has ZERO legal moves at 54 and ZERO at 63!
    // Meanwhile O (at 61=f8) can play at 63(h8) flipping 62(g8)! Then X can't play 54(g7) still -> X passes again -> game ends!
    uint64_t all_except_empty = ~((1ULL << 54) | (1ULL << 63));
    uint64_t O_pass = (1ULL << 61);
    uint64_t P_pass = all_except_empty ^ O_pass;

    P2C_CHECK(bb::get_moves(P_pass, O_pass) == 0ULL);
    P2C_CHECK(bb::get_moves(O_pass, P_pass) != 0ULL);

    int bm = -1;
    int sc_p = search::solve_endgame_ab_root(P_pass, O_pass, bm);
    P2C_CHECK(bm == MOVE_PASS);
    int naive_p = search::solve_minimax_naive(P_pass, O_pass);
    P2C_CHECK(sc_p == naive_p);

    int bm_o = -1;
    int sc_o = search::solve_endgame_ab_root(O_pass, P_pass, bm_o);
    P2C_CHECK(bm_o == 63); // h8
    P2C_CHECK(sc_p == -sc_o);
    // After O plays h8(63) flipping g8(62), O has 3 discs (61, 62, 63), P has 60 discs, 1 empty (54)
    // Neither has a move at 54 -> P wins 60 vs 3 + 1 empty = +58 for P, so sc_o == -58, sc_p == +58!
    P2C_CHECK(sc_p == 58);
    P2C_CHECK(sc_o == -58);

    // Verify FLAG_AFTER_PASS Bellman sign rule consistency:
    // State s0 (O_pass, P_pass) -> O moves -> State s1 (P_pass_after, O_pass_after) where P has 0 moves ->
    // Wait: if P has 0 moves, self-play skips recording the pass state and passes to O,
    // tagging the resulting consecutive O-to-move state s2 with FLAG_AFTER_PASS!
    // Here s1 is terminal, so let's construct a 2-empty case where after O plays, P passes, then O plays last empty:
    // Empty at 63(h8) and 55(h7). Put O at 61(f8), O at 39(h5), X at 62(g8), X at 47(h6), rest X.
    // At start (X to move):
    // Neighbors of 63(h8): 62(X), 55(empty), 54(X). So X has 0 moves at 63!
    // Neighbors of 55(h7): 47(X), 46(X), 54(X), 62(X), 63(empty). So X has 0 moves at 55!
    // O (at 61=f8, 39=h5): O can play 63(h8) flipping 62(g8). After that 55(h7) still has X at 47(h6) and O at 63(h8), wait:
    // Along col 7: 55(empty), 47(X), 39(O) -> BOTH X (via 63(O)?? No, 63 is O, 55 is empty, 47 is X -> X can't flip 63 without another X beyond 63) AND O (at 39 and 63) can play 55 flipping 47(X)!
    // Wait: if X can play 55? No, X at 55 sees 63(O) -> offboard, and 47(X) -> no flip. So X STILL has 0 moves at 55!
    // O plays 63(h8) -> X passes -> O plays 55(h7) (marked FLAG_AFTER_PASS) -> game ends!
    uint64_t empties2 = (1ULL << 55) | (1ULL << 63);
    uint64_t O_2 = (1ULL << 61) | (1ULL << 39);
    uint64_t P_2 = (~empties2) ^ O_2;
    P2C_CHECK(bb::get_moves(P_2, O_2) == 0ULL);
    P2C_CHECK(bb::get_moves(O_2, P_2) == (1ULL << 63) || bb::get_moves(O_2, P_2) == ((1ULL << 63) | (1ULL << 55)));

    // O plays 63:
    uint64_t fl63 = bb::calc_flip(O_2, P_2, 63);
    P2C_CHECK(fl63 == (1ULL << 62));
    Board after_o1 = apply_move(Board{O_2, P_2}, 63, fl63); // now P_2's turn
    P2C_CHECK(bb::get_moves(after_o1.P, after_o1.O) == 0ULL);
    // P passes -> back to O's turn (s_{t+1} gets FLAG_AFTER_PASS)
    Board s_after_pass = apply_pass(after_o1);
    P2C_CHECK(bb::get_moves(s_after_pass.P, s_after_pass.O) == (1ULL << 55));

    int bm_o2 = -1;
    int val_s0 = search::solve_endgame_ab_root(O_2, P_2, bm_o2);
    int val_s1 = search::solve_endgame_ab_root(s_after_pass.P, s_after_pass.O, bm_o2);
    // Because FLAG_AFTER_PASS is set on s_after_pass (same side O to move!),
    // Bellman target has SAME sign (not negated) if O had only move 63!
    // Here O also had move 55, so max(val via 63, val via 55) >= val_s1;
    // specifically playing 63 gives exact value == val_s1 (same sign!).
    P2C_CHECK(val_s0 >= val_s1);
    P2C_CHECK(val_s1 == search::solve_minimax_naive(s_after_pass.P, s_after_pass.O));

    // 2. Double-pass early terminal position (non-zero empties: e.g. 60 discs, 4 empties, no legal moves)
    // Put all 60 discs as X, 0 as O -> wipeout with 4 empties!
    uint64_t X_wipe = ~0xFULL;
    uint64_t O_wipe = 0ULL;
    P2C_CHECK(bb::get_moves(X_wipe, O_wipe) == 0ULL);
    P2C_CHECK(bb::get_moves(O_wipe, X_wipe) == 0ULL);
    int bm_w = -1;
    P2C_CHECK(search::solve_endgame_ab_root(X_wipe, O_wipe, bm_w) == 64);
    P2C_CHECK(bm_w == MOVE_NONE);
    P2C_CHECK(search::solve_endgame_ab_root(O_wipe, X_wipe, bm_w) == -64);
    P2C_CHECK(bm_w == MOVE_NONE);

    // Non-wipeout double-pass: corner isolated empties where neither side can move
    // Put 1 O at c1(2) (no line reaches 54, 55, 62, 63) and rest X except 4 empties at 54, 55, 62, 63.
    uint64_t empty4 = (1ULL << 63) | (1ULL << 62) | (1ULL << 55) | (1ULL << 54);
    uint64_t O_iso = (1ULL << 2); // c1
    uint64_t X_iso = (~empty4) ^ O_iso;
    P2C_CHECK(bb::get_moves(X_iso, O_iso) == 0ULL);
    P2C_CHECK(bb::get_moves(O_iso, X_iso) == 0ULL);
    // X has 59 discs, O has 1 disc, 4 empties -> X wins by (59 - 1) + 4 = +62
    P2C_CHECK(search::solve_endgame_ab_root(X_iso, O_iso, bm_w) == 62);
    P2C_CHECK(search::solve_endgame_ab_root(O_iso, X_iso, bm_w) == -62);
    P2C_CHECK(search::solve_minimax_naive(X_iso, O_iso) == 62);
    P2C_CHECK(search::solve_minimax_naive(O_iso, X_iso) == -62);

    std::printf("[PASS] pass sign-flip & early double-pass terminal tests\n");
}

struct SplitMix64Core {
    uint64_t state;
    explicit SplitMix64Core(uint64_t seed) : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

static bool check_never_flipped(uint64_t P, uint64_t O, uint64_t watch_mask, bool watch_is_P) {
    // Verify recursively across ALL legal continuations that no bit in watch_mask leaves watch side
    uint64_t watched = watch_is_P ? P : O;
    if ((watched & watch_mask) != watch_mask) return false;
    if ((P | O) == ~0ULL) return true;

    uint64_t moves = bb::get_moves(P, O);
    if (moves == 0ULL) {
        if (bb::get_moves(O, P) == 0ULL) return true;
        return check_never_flipped(O, P, watch_mask, !watch_is_P);
    }
    while (moves) {
        int sq = bb::ctz(moves);
        uint64_t fl = bb::calc_flip(P, O, sq);
        if (!check_never_flipped(O ^ fl, P ^ fl ^ (1ULL << sq), watch_mask, !watch_is_P)) {
            return false;
        }
        moves &= (moves - 1);
    }
    return true;
}

static void test_stability_soundness() {
    SplitMix64Core rng(0x57AB11177ULL);

    // 1. Verify compute_full_lines against naive coordinate oracle on 100,000 boards
    for (int iter = 0; iter < 100000; ++iter) {
        uint64_t occ = rng.next() | (rng.next() & rng.next());
        auto fl = search::compute_full_lines(occ);

        auto line_full = [&](int r0, int c0, int dr, int dc) -> bool {
            for (int sign : {-1, 1}) {
                int r = r0 + sign * dr;
                int c = c0 + sign * dc;
                while (r >= 0 && r < 8 && c >= 0 && c < 8) {
                    if (((occ >> (r * 8 + c)) & 1ULL) == 0ULL) return false;
                    r += sign * dr;
                    c += sign * dc;
                }
            }
            return ((occ >> (r0 * 8 + c0)) & 1ULL) != 0ULL;
        };

        uint64_t ref_h = 0, ref_v = 0, ref_d7 = 0, ref_d9 = 0;
        for (int sq = 0; sq < 64; ++sq) {
            int r = sq >> 3, c = sq & 7;
            uint64_t bit = 1ULL << sq;
            if (line_full(r, c, 0, 1))  ref_h  |= bit;
            if (line_full(r, c, 1, 0))  ref_v  |= bit;
            if (line_full(r, c, 1, -1)) ref_d7 |= bit;
            if (line_full(r, c, 1, 1))  ref_d9 |= bit;
        }
        P2C_CHECK(fl.h  == ref_h);
        P2C_CHECK(fl.v  == ref_v);
        P2C_CHECK(fl.d7 == ref_d7);
        P2C_CHECK(fl.d9 == ref_d9);
    }

    // 2. Exhaustive game-tree soundness on 300 random endgame positions (empties 1..8)
    int tested = 0;
    int non_zero_stable = 0;
    int stab_cutoffs = 0;
    while (tested < 300) {
        Board b = Board::initial();
        int consec_pass = 0;
        while (true) {
            int emp = b.empties();
            if (emp >= 1 && emp <= 8 && ((rng.next() & 3ULL) == 0ULL || emp <= 4)) {
                uint64_t sP = search::get_stable_discs(b.P, b.P | b.O);
                uint64_t sO = search::get_stable_discs(b.O, b.P | b.O);
                if (sP != 0ULL) {
                    P2C_CHECK((sP & b.P) == sP);
                    P2C_CHECK(check_never_flipped(b.P, b.O, sP, true));
                    ++non_zero_stable;
                }
                if (sO != 0ULL) {
                    P2C_CHECK((sO & b.O) == sO);
                    P2C_CHECK(check_never_flipped(b.P, b.O, sO, false));
                    ++non_zero_stable;
                }
                if (emp <= 6) {
                    int exact = search::solve_minimax_naive(b.P, b.O);
                    for (int t = -62; t <= 64; t += 4) {
                        int cut_sc = 0;
                        if (search::stability_cutoff(b.P, b.O, t - 1, t, emp, cut_sc)) {
                            if (cut_sc >= t) P2C_CHECK(exact >= cut_sc && cut_sc >= t);
                            else             P2C_CHECK(exact <= cut_sc && cut_sc <= t - 1);
                            ++stab_cutoffs;
                        }
                    }
                }
                ++tested;
                if (tested >= 300) break;
            }
            if (emp == 0 || consec_pass >= 2) break;
            uint64_t m = bb::get_moves(b.P, b.O);
            if (m == 0ULL) {
                b = apply_pass(b);
                ++consec_pass;
            } else {
                consec_pass = 0;
                int cnt = bb::popcount(m);
                int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
                for (int k = 0; k < pick; ++k) m &= (m - 1);
                int sq = bb::ctz(m);
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            }
        }
    }
    P2C_CHECK(non_zero_stable > 0);
    std::printf("[PASS] stability soundness (100k full-lines + 300 exhaustive endgame trees, %d stable sets, %d cutoffs verified)\n",
                non_zero_stable, stab_cutoffs);
}

static void test_mpc_safety() {
    const std::string tmp_csv = "/tmp/p2c_test_mpc_safety.csv";
    {
        std::ofstream ofs(tmp_csv);
        ofs << "ply_bucket,depth,d_shallow,a,b,sigma\n";
        ofs << "1,4,2,0.10,0.0,300.0\n";   // must be rejected (a <= 0.1)
        ofs << "1,6,2,-0.50,0.0,300.0\n";  // must be rejected (a <= 0.1)
        ofs << "1,8,4,1.05,4.0,320.0\n";   // accepted
    }
    search::MpcTable mpc;
    mpc.set_mean_leaf_sigma(1, 500.0f);
    P2C_CHECK(mpc.load_csv(tmp_csv));
    std::remove(tmp_csv.c_str());

    search::MpcEntry me{};
    P2C_CHECK(!mpc.get_entry(12, 4, me));
    P2C_CHECK(!mpc.get_entry(12, 6, me));
    P2C_CHECK(mpc.get_entry(12, 8, me));

    // mean_leaf_sigma_ must stay independent of load_csv (still 500.0f, not overwritten by 320.0f)
    P2C_CHECK(std::abs(mpc.mean_leaf_sigma(1) - 500.0f) < 1e-4f);
    P2C_CHECK(std::abs(mpc.neural_scale(750, 12) - 1.5f) < 1e-4f);
    P2C_CHECK(std::abs(mpc.neural_scale(100, 12) - 0.85f) < 1e-4f);
    P2C_CHECK(std::abs(mpc.neural_scale(1500, 12) - 1.60f) < 1e-4f);
    std::printf("[PASS] MPC slope guard (a > 0.1) & independent mean_leaf_sigma\n");
}

static void test_calc_flip_exact() {
    SplitMix64Core rng(0xCAFEBABE12345678ULL);
    for (int iter = 0; iter < 50000; ++iter) {
        const uint64_t r1 = rng.next();
        const uint64_t r2 = rng.next();
        const uint64_t occ = r1 | (rng.next() & 0x00FF00FF00FF00FFULL);
        const uint64_t P = occ & r2;
        const uint64_t O = occ & ~P;
        const uint64_t empty = ~occ;
        if (empty == 0ULL) continue;
        for (int sq = 0; sq < 64; ++sq) {
            const uint64_t ref = bb::scalar::calc_flip(P, O, sq);
            const uint64_t got = bb::calc_flip(P, O, sq);
            P2C_CHECK(got == ref);
            if (((empty >> sq) & 1ULL) != 0ULL) {
                const uint64_t unchk = bb::calc_flip_unchecked(P, O, sq);
                P2C_CHECK(unchk == ref);
            }
        }
    }
    std::printf("[PASS] calc_flip & calc_flip_unchecked exact across 50k random boards x 64 squares\n");
}


static void test_potential_mobility_exact() {
    SplitMix64Core rng(0x13A00001DEADBEEFULL);
    auto scalar_pot = [](uint64_t P, uint64_t O) -> uint64_t {
        const uint64_t empty = ~(P | O);
        uint64_t pot = 0ULL;
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                const int sq = r * 8 + c;
                if (((empty >> sq) & 1ULL) == 0ULL) continue;
                bool adj = false;
                for (int dr = -1; dr <= 1 && !adj; ++dr) {
                    for (int dc = -1; dc <= 1 && !adj; ++dc) {
                        if (dr == 0 && dc == 0) continue;
                        int nr = r + dr, nc = c + dc;
                        if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
                            if (((O >> (nr * 8 + nc)) & 1ULL) != 0ULL) adj = true;
                        }
                    }
                }
                if (adj) pot |= (1ULL << sq);
            }
        }
        return pot;
    };

    // Explicit A/H-file edge cases (no wrap-around and no dropped A/H stones)
    {
        const uint64_t a_file_o = 0x0101010101010101ULL;
        const uint64_t h_file_o = 0x8080808080808080ULL;
        P2C_CHECK(bb::get_potential_mobility_bb(0ULL, a_file_o) == scalar_pot(0ULL, a_file_o));
        P2C_CHECK(bb::get_potential_mobility_bb(0ULL, h_file_o) == scalar_pot(0ULL, h_file_o));
        P2C_CHECK(bb::get_potential_mobility_bb(0ULL, 1ULL << 0) == scalar_pot(0ULL, 1ULL << 0));
        P2C_CHECK(bb::get_potential_mobility_bb(0ULL, 1ULL << 7) == scalar_pot(0ULL, 1ULL << 7));
        P2C_CHECK(bb::get_potential_mobility_bb(0ULL, 1ULL << 56) == scalar_pot(0ULL, 1ULL << 56));
        P2C_CHECK(bb::get_potential_mobility_bb(0ULL, 1ULL << 63) == scalar_pot(0ULL, 1ULL << 63));
    }

    for (int iter = 0; iter < 10000; ++iter) {
        const uint64_t occ = rng.next() & (rng.next() | 0x8181818181818181ULL);
        const uint64_t P = occ & rng.next();
        const uint64_t O = occ & ~P;
        const uint64_t ref = scalar_pot(P, O);
        const uint64_t got = bb::get_potential_mobility_bb(P, O);
        P2C_CHECK(got == ref);
        uint64_t got_pot = 0ULL;
        const uint64_t got_moves = bb::get_moves_and_potential(P, O, got_pot);
        P2C_CHECK(got_moves == bb::get_moves(P, O));
        P2C_CHECK(got_pot == ref);
    }
    std::printf("[PASS] get_potential_mobility_bb & get_moves_and_potential exact across 10k boards (incl. A/H files)\n");
}

static void test_last_flip_and_flip_context_exact() {
    SplitMix64Core rng(0x13A00002CAFEBABEULL);
    for (int iter = 0; iter < 10000; ++iter) {
        // 1. FlipContext & FlipContextHybrid vs scalar::calc_flip across all empty squares
        const uint64_t occ = rng.next() | (rng.next() & 0x00FF00FF00FF00FFULL);
        const uint64_t P = occ & rng.next();
        const uint64_t O = occ & ~P;
        const uint64_t empty = ~occ;
        const bb::FlipContext fctx(P, O);
        const bb::FlipContextHybrid hfctx(P, O);
        uint64_t e = empty;
        while (e) {
            const int sq = bb::ctz(e);
            e &= e - 1ULL;
            const uint64_t ref = bb::scalar::calc_flip(P, O, sq);
            P2C_CHECK(fctx.calc_flip(sq) == ref);
            P2C_CHECK(hfctx.calc_flip_unchecked(sq) == ref);
        }

        // 2. lone_empties_gpr vs 4-quadrant reference (bias sparse empties on half of iters)
        const uint64_t emp_test = (iter & 1) ? (empty & rng.next() & rng.next()) : empty;
        uint64_t lone_ref = 0ULL;
        for (int q = 0; q < 4; ++q) {
            const uint64_t qe = emp_test & QUADRANT_MASK[q];
            if (qe != 0ULL && (qe & (qe - 1ULL)) == 0ULL) lone_ref |= qe;
        }
        P2C_CHECK(bb::lone_empties_gpr(emp_test) == lone_ref);

        // 3. bb::rbit64 vs bb::rbit64_portable
        const uint64_t rv = rng.next();
        P2C_CHECK(bb::rbit64(rv) == bb::rbit64_portable(rv));
        P2C_CHECK(bb::rbit64(bb::rbit64(rv)) == rv);

        // 4. count_last_flip_fast vs popcount(scalar::calc_flip) on 1-empty board
        const int pos = iter & 63;
        const uint64_t emp_bit = 1ULL << pos;
        const uint64_t P1 = rng.next() & ~emp_bit;
        const uint64_t O1 = ~(P1 | emp_bit);
        const int ref_p = bb::popcount(bb::scalar::calc_flip(P1, O1, pos));
        const int ref_o = bb::popcount(bb::scalar::calc_flip(O1, P1, pos));
        P2C_CHECK(bb::count_last_flip_fast(P1, pos) == ref_p);
        P2C_CHECK(bb::count_last_flip_fast(O1, pos) == ref_o);
    }
    // Regression: A1 (bit 0) set in P with opponent-only lo rays (notO & ml == 0)
    // must not false-flip when ml & P == 0 (verifies non-ARM64 FlipContextHybrid & (ml & P) fix).
    {
        auto portable_hybrid_calc_flip = [](uint64_t P, uint64_t O, int sq) noexcept -> uint64_t {
            const auto& rm = bb::detail::DIRECT_RAY_MASKS[static_cast<size_t>(sq)];
            const uint64_t notO = ~O;
            uint64_t f = 0ULL;
            for (int d = 0; d < 4; ++d) {
                const uint64_t mh    = rm.hi[d];
                const uint64_t oh    = mh & notO;
                const uint64_t out_h = (oh & (~oh + 1ULL)) & P;
                f |= out_h ? (mh & (out_h - 1ULL)) : 0ULL;

                const uint64_t ml    = rm.lo[d];
                const uint64_t out_l = (0x8000000000000000ULL >> __builtin_clzll((notO & ml) | 1ULL)) & (ml & P);
                f |= ml & (0ULL - (out_l << 1));
            }
            return f;
        };

        struct Bit0Case { uint64_t P; uint64_t O; int sq; };
        const Bit0Case cases[] = {
            // A1 (bit 0) in P, B1..G1 (bits 1..6) in O, play H1 (sq=7): legal horizontal flip B1..G1, no false vertical/diag flips
            { (1ULL << 0), 0x000000000000007EULL, 7 },
            // A1 (bit 0) in P, B1..G1 in O, play H8 (sq=63): A2..A7/B2..G7 empty/O, diag lo ray must NOT false-flip via bit 0
            { (1ULL << 0), 0x004020100804027EULL, 63 },
            // A1 (bit 0) in P, A2..A7 (col 0) in O, play A8 (sq=56)
            { (1ULL << 0), 0x0001010101010100ULL, 56 },
            // A1 (bit 0) in P, B1..F1 in O, play G1 (sq=6) while col 0/diag have opponent stones from G1..A1? (G1 lo dir hits A1, others don't)
            { (1ULL << 0), 0x000000000000003EULL, 6 },
            // A1 (bit 0) in P, opponent-only along B2..G2 (no P on row 1), play H2 (sq=15)
            { (1ULL << 0), 0x0000000000007E00ULL, 15 },
            // A1 (bit 0) in P, opponent-only along B1..E1, play F1 (sq=5) with empty/O on other rays
            { (1ULL << 0) | (1ULL << 63), 0x008040201008041EULL, 5 }
        };
        for (const auto& c : cases) {
            P2C_CHECK((c.P & c.O) == 0ULL);
            P2C_CHECK(((c.P | c.O) & (1ULL << c.sq)) == 0ULL);
            const bb::FlipContext fctx(c.P, c.O);
            const bb::FlipContextHybrid hfctx(c.P, c.O);
            const uint64_t ref = bb::scalar::calc_flip(c.P, c.O, c.sq);
            P2C_CHECK(fctx.calc_flip(c.sq) == ref);
            P2C_CHECK(hfctx.calc_flip_unchecked(c.sq) == ref);
            P2C_CHECK(bb::calc_flip_unchecked(c.P, c.O, c.sq) == ref);
            P2C_CHECK(portable_hybrid_calc_flip(c.P, c.O, c.sq) == ref);
        }
        // Random boards forced with bit-0 in P and dense O across lo rays
        for (int iter = 0; iter < 1000; ++iter) {
            const uint64_t O = (rng.next() | rng.next()) & ~1ULL;
            const uint64_t P = ((rng.next() & ~O) | 1ULL);
            const uint64_t emp = ~(P | O);
            const bb::FlipContext fctx(P, O);
            const bb::FlipContextHybrid hfctx(P, O);
            uint64_t e = emp;
            while (e) {
                const int sq = bb::ctz(e);
                e &= e - 1ULL;
                const uint64_t ref = bb::scalar::calc_flip(P, O, sq);
                P2C_CHECK(fctx.calc_flip(sq) == ref);
                P2C_CHECK(hfctx.calc_flip_unchecked(sq) == ref);
                P2C_CHECK(bb::calc_flip_unchecked(P, O, sq) == ref);
                P2C_CHECK(portable_hybrid_calc_flip(P, O, sq) == ref);
            }
        }
    }
    std::printf("[PASS] count_last_flip_fast, FlipContext/Hybrid (incl. bit-0 lo-ray), lone_empties_gpr & rbit64 exact across 10k boards\n");
}

static void test_compute_parity_exact() {
    auto ref_parity = [](uint64_t P, uint64_t O) noexcept -> uint8_t {
        const uint64_t emp = ~(P | O);
        uint8_t parity = 0;
        for (int q = 0; q < 4; ++q) {
            if (bb::popcount(emp & QUADRANT_MASK[q]) & 1) {
                parity |= static_cast<uint8_t>(1u << q);
            }
        }
        return parity;
    };

    // Single-empty-square boards across all 64 squares + all-full / all-empty
    P2C_CHECK(compute_parity(~0ULL, 0ULL) == 0u);
    P2C_CHECK(compute_parity(0ULL, 0ULL) == 0u);
    for (int sq = 0; sq < 64; ++sq) {
        const uint64_t emp = 1ULL << sq;
        const uint64_t P   = (~emp) & 0xAAAAAAAAAAAAAAAAULL;
        const uint64_t O   = (~emp) & ~P;
        P2C_CHECK(compute_parity(P, O) == ref_parity(P, O));
    }

    SplitMix64Core rng(0x13A0000399887766ULL);
    for (int iter = 0; iter < 10000; ++iter) {
        const uint64_t occ = rng.next() | (rng.next() & 0x00FF00FF00FF00FFULL);
        const uint64_t P   = occ & rng.next();
        const uint64_t O   = occ & ~P;
        P2C_CHECK(compute_parity(P, O) == ref_parity(P, O));
    }
    std::printf("[PASS] compute_parity pure-GPR 9-op XOR fold exact across 64 single-empty + 10k random boards\n");
}


static void test_phase_e44b_neon_rbit_exact() {
    using namespace p2c;
    using namespace p2c::search;
    SplitMix64Core rng(0xE44B00CAFE123456ULL);

    auto check_board = [&](uint64_t P, uint64_t O) {
        const uint64_t m_ref = bb::scalar::get_moves(P, O);
        const uint64_t m_act = bb::get_moves(P, O);
        P2C_CHECK(m_act == m_ref);
#if defined(__ARM_NEON) || defined(__aarch64__)
        P2C_CHECK(bb::neon::get_moves_neon_rbit(P, O) == m_ref);
        P2C_CHECK(bb::neon::get_moves_neon_rbit(P, O) == bb::neon::get_moves_okuhara(P, O));
#endif
        const bb::FlipContextNeonRbit fctx_r(P, O);
        const bb::FlipContextSqTable  fctx_sq(P, O);
        uint64_t emp = ~(P | O);
        while (emp) {
            const int sq = bb::ctz(emp);
            emp &= (emp - 1ULL);
            const uint64_t fl_ref = bb::scalar::calc_flip(P, O, sq);
            const uint64_t fl_r   = fctx_r.calc_flip_unchecked(sq);
            P2C_CHECK(fl_r == fl_ref);
            P2C_CHECK(bb::calc_flip_sq_table(P, O, sq) == fl_ref);
            P2C_CHECK(fctx_sq.calc_flip_unchecked(sq) == fl_ref);
#if defined(__ARM_NEON) || defined(__aarch64__)
            P2C_CHECK(bb::neon::calc_flip_neon_rbit(P, O, sq) == fl_ref);
#endif
        }
    };

    // Edge cases: initial, corners, edges, all-black, all-white, pass boards
    {
        const Board init = Board::initial();
        check_board(init.P, init.O);
        check_board(0x8100000000000081ULL, 0x4281000000008142ULL & ~0x8100000000000081ULL);
        check_board(0xFF818181818181FFULL, 0x007E7E7E7E7E7E00ULL);
        check_board(~1ULL, 0ULL);
        check_board(0ULL, ~1ULL);
        check_board(0x0000000000000001ULL, 0xFFFFFFFFFFFFFFFCULL);
        check_board(0xFFFFFFFFFFFFFFFCULL, 0x0000000000000001ULL);
    }

    // 50,000 random boards
    for (int iter = 0; iter < 50000; ++iter) {
        const uint64_t occ = rng.next() | (rng.next() & 0x00FF00FF00FF00FFULL);
        const uint64_t P   = occ & rng.next();
        const uint64_t O   = occ & ~P;
        check_board(P, O);
    }

    // 1-empty leaf: verify count_last_flip_rbit_one & eval_last1_rbit_pair<false/true> vs solve_1_exact / solve_1_nws
    // across P-move, pass (O-move), double-pass, all 64 squares, and alpha in [-64..64]
    uint64_t dummy_nodes = 0;
    for (int iter = 0; iter < 4096; ++iter) {
        const int pos = iter & 63;
        const uint64_t mask = ~(1ULL << pos);
        uint64_t P1 = rng.next() & mask;
        if ((iter & 7) == 0) P1 = 0ULL;                    // force P pass
        else if ((iter & 7) == 1) P1 = mask;               // force O pass
        else if ((iter & 7) == 2) P1 &= ~p2c::FLIP_NEIGHBOR_MASK[pos]; // force P pass via no neighbor
        const uint64_t O1 = (~P1) & mask;

        const int ref_cnt = bb::popcount(bb::scalar::calc_flip(P1, O1, pos));
        P2C_CHECK(bb::count_last_flip_rbit_one(P1, pos) == ref_cnt);
        P2C_CHECK(bb::count_last_flip_fast(P1, pos) == ref_cnt);

        const int score   = 2 * bb::popcount(P1) - 62;
        const int pass_sc = score - ((score <= 0) ? 2 : 0);
        const int ex_rbit = bb::eval_last1_rbit_pair<false>(P1, pos, score, pass_sc, -65);
        const int ex_ref  = p2c::search::detail::solve_1_exact(P1, pos, dummy_nodes);
        P2C_CHECK(ex_rbit == ex_ref);

        // Verify exact NWS decision equivalence across all alpha in [-64..64] on subset, and key alphas on all
        const int a_lo = (iter < 256) ? -64 : std::max(-64, ex_ref - 4);
        const int a_hi = (iter < 256) ?  64 : std::min( 64, ex_ref + 4);
        for (int a = a_lo; a <= a_hi; ++a) {
            const int nws_rbit = bb::eval_last1_rbit_pair<true>(P1, pos, score, pass_sc, a);
            const int nws_ref  = p2c::search::detail::solve_1_nws(P1, a, pos, dummy_nodes);
            P2C_CHECK((nws_rbit > a) == (ex_ref > a));
            P2C_CHECK((nws_rbit > a) == (nws_ref > a));
            if (nws_rbit > a) {
                P2C_CHECK(nws_rbit <= ex_ref);
            } else {
                P2C_CHECK(nws_rbit >= ex_ref);
            }
        }
    }
    std::printf("[PASS] Phase E44-B/C NEON-Rbit & FLIP_SQ_TABLE exact (50,000 boards get_moves + FlipContextNeonRbit + FlipContextSqTable + 4,096 1-empty leaves exact/NWS)\n");
}

int main() {
    test_div128();
    test_final_disc_diff();
    test_compute_parity_exact();
    test_calc_flip_exact();
    test_potential_mobility_exact();
    test_last_flip_and_flip_context_exact();
    test_pass_and_terminal_signs();
    test_stability_soundness();
    {
        // P2-6: out-of-range empties must safely return false (not trigger thr=-64)
        int out_sc = 0;
        const Board b = Board::initial();
        P2C_CHECK(!search::stability_cutoff(b.P, b.O, 0, 1, -1, out_sc));
        P2C_CHECK(!search::stability_cutoff(b.P, b.O, 0, 1, 65, out_sc));
    }
    test_mpc_safety();
    test_phase_e44b_neon_rbit_exact();
    std::printf("All test_core checks PASSED!\n");
    return 0;
}
