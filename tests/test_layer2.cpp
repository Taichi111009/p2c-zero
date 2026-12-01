#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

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

static std::vector<Board> generate_endgame_positions() {
    // Target 1,000 positions across empties = 1..12:
    // empties 1..10: 90 each (900), empties 11: 50, empties 12: 50
    int quota[13] = {0, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 50, 50};
    int collected[13] = {};
    int remaining = 1000;

    std::vector<Board> out;
    out.reserve(1000);
    SplitMix64 rng(0xCAFEBABE12345678ULL);

    // Seed explicit pass / early-double-pass test positions first
    // 1) Double-pass early terminal at 4 empties
    {
        uint64_t empty4 = (1ULL << 63) | (1ULL << 62) | (1ULL << 55) | (1ULL << 54);
        uint64_t O_iso = 1ULL;
        uint64_t X_iso = (~empty4) ^ O_iso;
        out.push_back(Board{X_iso, O_iso});
        ++collected[4];
        --remaining;
    }
    // 2) Single-pass at 2 empties
    {
        uint64_t empty2 = (1ULL << 54) | (1ULL << 63);
        uint64_t O_pass = (1ULL << 61);
        uint64_t P_pass = (~empty2) ^ O_pass;
        out.push_back(Board{P_pass, O_pass});
        ++collected[2];
        --remaining;
    }

    while (remaining > 0) {
        Board b = Board::initial();
        int consec_pass = 0;
        while (true) {
            int emp = b.empties();
            if (emp >= 1 && emp <= 12 && collected[emp] < quota[emp]) {
                // Sample with slight probability so we don't just take correlated consecutive plies
                if ((rng.next() & 3ULL) == 0ULL || emp <= 4 || bb::get_moves(b.P, b.O) == 0ULL) {
                    out.push_back(b);
                    ++collected[emp];
                    --remaining;
                    if (remaining == 0) break;
                }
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
    return out;
}

int main() {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<Board> positions = generate_endgame_positions();
    assert(positions.size() == 1000);

    std::atomic<size_t> next_idx{0};
    std::atomic<int> pass_positions{0};
    std::atomic<int> double_pass_positions{0};

    unsigned int num_threads = std::thread::hardware_concurrency();
    if (num_threads == 0) num_threads = 4;
    if (num_threads > 8) num_threads = 8;

    std::vector<std::thread> workers;
    for (unsigned int t = 0; t < num_threads; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= positions.size()) break;
                const Board b = positions[i];

                int naive_sc = search::solve_minimax_naive(b.P, b.O);
                int best_move = -1;
                int ab_sc = search::solve_endgame_ab_root(b.P, b.O, best_move);
                assert(ab_sc == naive_sc);

                uint64_t moves = bb::get_moves(b.P, b.O);
                if (moves == 0ULL) {
                    if (bb::get_moves(b.O, b.P) == 0ULL) {
                        assert(best_move == MOVE_NONE);
                        double_pass_positions.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        assert(best_move == MOVE_PASS);
                        pass_positions.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    assert(best_move >= 0 && best_move < 64);
                    assert(((moves >> best_move) & 1ULL) != 0ULL);
                    uint64_t fl = bb::calc_flip(b.P, b.O, best_move);
                    Board child = apply_move(b, best_move, fl);
                    int child_naive = -search::solve_minimax_naive(child.P, child.O);
                    assert(child_naive == naive_sc);
                }
            }
        });
    }
    for (auto& w : workers) w.join();

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("[PASS] Layer 2 CI: 1,000/1,000 endgame positions (empties 1..12) 0 errors, 100%% optimal move match "
                "(passes=%d, double_pass=%d, %.1f ms on %u threads)\n",
                pass_positions.load(), double_pass_positions.load(), ms, num_threads);
    return 0;
}
