#include <cassert>
#include <cstdio>
#include <cstdlib>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/types.hpp"
#include "search/endgame.hpp"

using namespace p2c;

static void test_div128() {
    // Explicit critical boundary cases
    assert(floor_div128(-1) == -1);
    assert(ceil_div128(0) == 0);
    assert(floor_div128(-1) < ceil_div128(0));

    assert(floor_div128(-128) == -1);
    assert(ceil_div128(-128) == -1);
    assert(floor_div128(-129) == -2);
    assert(ceil_div128(-129) == -1);

    assert(floor_div128(0) == 0);
    assert(ceil_div128(1) == 1);
    assert(floor_div128(127) == 0);
    assert(ceil_div128(127) == 1);
    assert(floor_div128(128) == 1);
    assert(ceil_div128(128) == 1);
    assert(floor_div128(129) == 1);
    assert(ceil_div128(129) == 2);

    assert(floor_div128(-SCORE_MAX) == -64);
    assert(ceil_div128(SCORE_MAX) == 64);

    // Exhaustive check across [-20000, +20000]
    for (int x = -20000; x <= 20000; ++x) {
        int fl = floor_div128(x);
        int ce = ceil_div128(x);
        assert(fl * 128 <= x);
        assert((fl + 1) * 128 > x);
        assert(ce * 128 >= x);
        assert((ce - 1) * 128 < x);
        if (x < 20000) {
            // Non-degenerate window preservation for any alpha < beta
            assert(floor_div128(x) < ceil_div128(x + 1));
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
            assert((P & O) == 0ULL);

            int d = final_disc_diff(P, O);
            int d_rev = final_disc_diff(O, P);
            int empties = 64 - p - o;

            // Antisymmetry
            assert(d == -d_rev);
            // Always even in standard 8x8 Othello
            assert((d & 1) == 0);
            // Range [-64, +64]
            assert(d >= -64 && d <= 64);
            // Official WOF rule
            if (p > o) {
                assert(d == (p - o) + empties);
            } else if (p < o) {
                assert(d == (p - o) - empties);
            } else {
                assert(d == 0);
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

    assert(bb::get_moves(P_pass, O_pass) == 0ULL);
    assert(bb::get_moves(O_pass, P_pass) != 0ULL);

    int bm = -1;
    int sc_p = search::solve_endgame_ab_root(P_pass, O_pass, bm);
    assert(bm == MOVE_PASS);
    int naive_p = search::solve_minimax_naive(P_pass, O_pass);
    assert(sc_p == naive_p);

    int bm_o = -1;
    int sc_o = search::solve_endgame_ab_root(O_pass, P_pass, bm_o);
    assert(bm_o == 63); // h8
    assert(sc_p == -sc_o);
    // After O plays h8(63) flipping g8(62), O has 3 discs (61, 62, 63), P has 60 discs, 1 empty (54)
    // Neither has a move at 54 -> P wins 60 vs 3 + 1 empty = +58 for P, so sc_o == -58, sc_p == +58!
    assert(sc_p == 58);
    assert(sc_o == -58);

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
    assert(bb::get_moves(P_2, O_2) == 0ULL);
    assert(bb::get_moves(O_2, P_2) == (1ULL << 63) || bb::get_moves(O_2, P_2) == ((1ULL << 63) | (1ULL << 55)));

    // O plays 63:
    uint64_t fl63 = bb::calc_flip(O_2, P_2, 63);
    assert(fl63 == (1ULL << 62));
    Board after_o1 = apply_move(Board{O_2, P_2}, 63, fl63); // now P_2's turn
    assert(bb::get_moves(after_o1.P, after_o1.O) == 0ULL);
    // P passes -> back to O's turn (s_{t+1} gets FLAG_AFTER_PASS)
    Board s_after_pass = apply_pass(after_o1);
    assert(bb::get_moves(s_after_pass.P, s_after_pass.O) == (1ULL << 55));

    int bm_o2 = -1;
    int val_s0 = search::solve_endgame_ab_root(O_2, P_2, bm_o2);
    int val_s1 = search::solve_endgame_ab_root(s_after_pass.P, s_after_pass.O, bm_o2);
    // Because FLAG_AFTER_PASS is set on s_after_pass (same side O to move!),
    // Bellman target has SAME sign (not negated) if O had only move 63!
    // Here O also had move 55, so max(val via 63, val via 55) >= val_s1;
    // specifically playing 63 gives exact value == val_s1 (same sign!).
    assert(val_s0 >= val_s1);
    assert(val_s1 == search::solve_minimax_naive(s_after_pass.P, s_after_pass.O));

    // 2. Double-pass early terminal position (non-zero empties: e.g. 60 discs, 4 empties, no legal moves)
    // Put all 60 discs as X, 0 as O -> wipeout with 4 empties!
    uint64_t X_wipe = ~0xFULL;
    uint64_t O_wipe = 0ULL;
    assert(bb::get_moves(X_wipe, O_wipe) == 0ULL);
    assert(bb::get_moves(O_wipe, X_wipe) == 0ULL);
    int bm_w = -1;
    assert(search::solve_endgame_ab_root(X_wipe, O_wipe, bm_w) == 64);
    assert(bm_w == MOVE_NONE);
    assert(search::solve_endgame_ab_root(O_wipe, X_wipe, bm_w) == -64);
    assert(bm_w == MOVE_NONE);

    // Non-wipeout double-pass: corner isolated empties where neither side can move
    // Put 1 O at c1(2) (no line reaches 54, 55, 62, 63) and rest X except 4 empties at 54, 55, 62, 63.
    uint64_t empty4 = (1ULL << 63) | (1ULL << 62) | (1ULL << 55) | (1ULL << 54);
    uint64_t O_iso = (1ULL << 2); // c1
    uint64_t X_iso = (~empty4) ^ O_iso;
    assert(bb::get_moves(X_iso, O_iso) == 0ULL);
    assert(bb::get_moves(O_iso, X_iso) == 0ULL);
    // X has 59 discs, O has 1 disc, 4 empties -> X wins by (59 - 1) + 4 = +62
    assert(search::solve_endgame_ab_root(X_iso, O_iso, bm_w) == 62);
    assert(search::solve_endgame_ab_root(O_iso, X_iso, bm_w) == -62);
    assert(search::solve_minimax_naive(X_iso, O_iso) == 62);
    assert(search::solve_minimax_naive(O_iso, X_iso) == -62);

    std::printf("[PASS] pass sign-flip & early double-pass terminal tests\n");
}

int main() {
    test_div128();
    test_final_disc_diff();
    test_pass_and_terminal_signs();
    std::printf("All test_core checks PASSED!\n");
    return 0;
}
