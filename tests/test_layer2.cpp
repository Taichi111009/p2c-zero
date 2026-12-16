#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>

#include "test_common.hpp"

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "search/endgame.hpp"
#include "search/tt.hpp"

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
    int quota[13] = {0, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 50, 50};
    int collected[13] = {};
    int remaining = 1000;

    std::vector<Board> out;
    out.reserve(1000);
    SplitMix64 rng(0xCAFEBABE12345678ULL);

    // Double-pass early terminal at 4 empties
    {
        uint64_t empty4 = (1ULL << 63) | (1ULL << 62) | (1ULL << 55) | (1ULL << 54);
        uint64_t O_iso = (1ULL << 2);
        uint64_t X_iso = (~empty4) ^ O_iso;
        out.push_back(Board{X_iso, O_iso});
        ++collected[4];
        --remaining;
    }
    // Single-pass at 2 empties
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
    P2C_CHECK(positions.size() == 1000);

    std::atomic<size_t> next_idx{0};
    std::atomic<int> pass_positions{0};
    std::atomic<int> double_pass_positions{0};

    unsigned int num_threads = std::thread::hardware_concurrency();
    if (num_threads == 0) num_threads = 4;
    if (num_threads > 8) num_threads = 8;

    std::vector<std::thread> workers;
    for (unsigned int t = 0; t < num_threads; ++t) {
        workers.emplace_back([&, t]() {
            search::TranspositionTable tt(8); // 8 MiB per worker
            uint8_t gen = static_cast<uint8_t>(t + 1);
            while (true) {
                size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= positions.size()) break;
                const Board b = positions[i];

                int naive_sc = search::solve_minimax_naive(b.P, b.O);

                int bm_ab = -1;
                int ab_sc = search::solve_endgame_ab_root(b.P, b.O, bm_ab);
                P2C_CHECK(ab_sc == naive_sc);

                int bm_nws = -1;
                uint64_t nodes = 0;
                gen = static_cast<uint8_t>((gen + 1) & 0x7F);
                int nws_sc = search::solve_endgame_nws(b.P, b.O, tt, gen, bm_nws, nodes, 0);
                P2C_CHECK(nws_sc == naive_sc);

                uint64_t moves = bb::get_moves(b.P, b.O);
                if (moves == 0ULL) {
                    if (bb::get_moves(b.O, b.P) == 0ULL) {
                        P2C_CHECK(bm_ab == MOVE_NONE);
                        P2C_CHECK(bm_nws == MOVE_NONE);
                        double_pass_positions.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        P2C_CHECK(bm_ab == MOVE_PASS);
                        P2C_CHECK(bm_nws == MOVE_PASS);
                        pass_positions.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    P2C_CHECK(bm_ab >= 0 && bm_ab < 64 && ((moves >> bm_ab) & 1ULL));
                    P2C_CHECK(bm_nws >= 0 && bm_nws < 64 && ((moves >> bm_nws) & 1ULL));
                    uint64_t fl_ab = bb::calc_flip(b.P, b.O, bm_ab);
                    Board ch_ab = apply_move(b, bm_ab, fl_ab);
                    P2C_CHECK(-search::solve_minimax_naive(ch_ab.P, ch_ab.O) == naive_sc);

                    uint64_t fl_nws = bb::calc_flip(b.P, b.O, bm_nws);
                    Board ch_nws = apply_move(b, bm_nws, fl_nws);
                    P2C_CHECK(-search::solve_minimax_naive(ch_nws.P, ch_nws.O) == naive_sc);
                }
            }
        });
    }
    for (auto& w : workers) w.join();

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("[PASS] Layer 2 CI: 1,000/1,000 endgame positions (TT OFF + TT ON/NWS) 0 errors, 100%% optimal move match "
                "(passes=%d, double_pass=%d, %.1f ms on %u threads)\n",
                pass_positions.load(), double_pass_positions.load(), ms, num_threads);
    return 0;
}
