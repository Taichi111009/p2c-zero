#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "test_common.hpp"

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "search/endgame.hpp"
#include "search/tt.hpp"

using namespace p2c;

struct FfoProblem {
    int id;
    std::string board64;
    char side;
    int expected_score;
    std::string expected_move;
};

static std::vector<FfoProblem> load_ffo_file(const char* path) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open FFO file: %s\n", path);
        std::abort();
    }
    std::vector<FfoProblem> list;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        FfoProblem p{};
        if (iss >> p.id >> p.board64 >> p.side >> p.expected_score >> p.expected_move) {
            list.push_back(p);
        }
    }
    return list;
}

int main(int argc, char** argv) {
    size_t limit = 1; // M1-b pre-optimization baseline: FFO #40
    size_t tt_mb = 128;
    bool tt_explicit = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--all") {
            limit = 20;
            if (!tt_explicit) tt_mb = 256;
        } else if (arg == "--limit" && i + 1 < argc) {
            int n = std::atoi(argv[++i]);
            if (n < 1) n = 1;
            if (n > 20) n = 20;
            limit = static_cast<size_t>(n);
        } else if (arg == "--tt-mb" && i + 1 < argc) {
            int m = std::atoi(argv[++i]);
            if (m >= 1) {
                tt_mb = static_cast<size_t>(m);
                tt_explicit = true;
            }
        }
    }

    auto problems = load_ffo_file("data/ffo40_59.pos");
    P2C_CHECK(problems.size() == 20);
    if (limit > problems.size()) limit = problems.size();

    search::TranspositionTable tt(tt_mb);

    std::printf("=== Layer 3 FFO Benchmark (%zu problems, TT=%zu MiB) ===\n", limit, tt_mb);
    std::printf("  ID   Emp   Score  Exp   Move       Nodes        Time(ms)     MNPS\n");

    uint64_t total_nodes = 0;
    double total_ms = 0.0;

    for (size_t i = 0; i < limit; ++i) {
        const auto& p = problems[i];
        Board b = board_from_string(p.board64, p.side);
        int empties = b.empties();

        tt.clear();
        int best_move = MOVE_NONE;
        uint64_t nodes = 0;

        auto t0 = std::chrono::steady_clock::now();
        int score = search::solve_endgame_nws(b.P, b.O, tt, 1, best_move, nodes, 0);
        auto t1 = std::chrono::steady_clock::now();

        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double mnps = (ms > 0.0) ? (static_cast<double>(nodes) / (ms * 1000.0)) : 0.0;
        total_nodes += nodes;
        total_ms += ms;

        std::string mv_str = move_to_string(best_move);
        std::printf("  #%-2d   %2d   %+4d  %+4d   %-4s  %12llu   %10.2f   %6.2f\n",
                    p.id, empties, score, p.expected_score, mv_str.c_str(),
                    static_cast<unsigned long long>(nodes), ms, mnps);
        std::fflush(stdout);

        P2C_CHECK(score == p.expected_score);
        uint64_t legal = bb::get_moves(b.P, b.O);
        P2C_CHECK(best_move >= 0 && best_move < 64 && ((legal >> best_move) & 1ULL));
    }

    double total_mnps = (total_ms > 0.0) ? (static_cast<double>(total_nodes) / (total_ms * 1000.0)) : 0.0;
    std::printf("------------------------------------------------------------------------\n");
    std::printf("  TOTAL (%zu/%zu PASS): nodes=%llu, time=%.2f ms (%.3f s), %.2f MNPS\n",
                limit, limit, static_cast<unsigned long long>(total_nodes),
                total_ms, total_ms / 1000.0, total_mnps);
    return 0;
}
