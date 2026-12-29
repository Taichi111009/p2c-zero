#include <algorithm>
#include <array>
#include <atomic>
#include "test_common.hpp"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/types.hpp"
#include "eval/eval_baseline.hpp"
#include "eval/eval_p2core.hpp"
#include "search/endgame.hpp"
#include "search/mpc.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"

using namespace p2c;
using namespace p2c::search;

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

static void verify_tt_integrity(const TranspositionTable& tt) {
    const size_t n_buckets = tt.num_buckets();
    const TTBucket* buckets = tt.data_ptr();
    size_t populated = 0;

    for (size_t i = 0; i < n_buckets; ++i) {
        for (int w = 0; w < 4; ++w) {
            const uint64_t d = __atomic_load_n(&buckets[i].data[w], __ATOMIC_RELAXED);
            if ((d >> 63) == 0ULL) continue;
            ++populated;

            const TTData td = TranspositionTable::unpack_raw(d);
            const int16_t lo = td.score_lo;
            const int16_t hi = td.score_hi;
            const bool is_exact = td.is_exact;

            P2C_CHECK(std::abs(lo) < SCORE_ABORT);
            P2C_CHECK(std::abs(hi) < SCORE_ABORT);
            if (is_exact) {
                P2C_CHECK(lo == -SCORE_INF || (lo >= -64 && lo <= 64));
                P2C_CHECK(hi ==  SCORE_INF || (hi >= -64 && hi <= 64));
            } else {
                P2C_CHECK(lo == -SCORE_INF || (lo >= -SCORE_MAX && lo <= SCORE_MAX));
                P2C_CHECK(hi ==  SCORE_INF || (hi >= -SCORE_MAX && hi <= SCORE_MAX));
            }
            if (lo > -SCORE_INF && hi < SCORE_INF) {
                P2C_CHECK(lo <= hi);
            }
        }
    }
    P2C_CHECK(populated > 0);
}

static void test_mpc_eg_d2_and_csv() {
    constexpr std::array<int, 8> kExpectedShallow = {1, 2, 3, 2, 3, 4, 5, 4};
    for (int d = 3; d <= 10; ++d) {
        P2C_CHECK(eg_d2_shallow_depth(d) == kExpectedShallow[d - 3]);
    }

    MpcTable mpc;
    P2C_CHECK(mpc.load_csv("data/mpc_default.csv"));

    for (int pb = 0; pb < 6; ++pb) {
        for (int d = 3; d <= 10; ++d) {
            MpcEntry e{};
            P2C_CHECK(mpc.get_entry(pb * 10, d, e));
            P2C_CHECK(e.valid && e.sigma > 0.0f);
        }
    }

    // Dynamic t schedule increases monotonically when empties <= 24
    float t25 = mpc.effective_t(1.28f, 25, true);
    float t24 = mpc.effective_t(1.28f, 24, true);
    float t16 = mpc.effective_t(1.28f, 16, true);
    P2C_CHECK(t25 == 1.28f);
    P2C_CHECK(t24 == 1.28f);
    P2C_CHECK(t16 > t24);
    P2C_CHECK(mpc.effective_t(1.28f, 10, false) == 1.28f);
    P2C_CHECK(mpc.effective_t(3.30f, 16, true) == 3.30f);
    P2C_CHECK(mpc.effective_t(2.60f, 16, true) == 2.60f);

    // Neural-MPC scale clamp [0.85, 1.60] and fallback 1.0 when sigma == 0
    P2C_CHECK(mpc.neural_scale(0, 20) == 1.0f);
    P2C_CHECK(mpc.neural_scale(1, 20) == 0.85f);
    P2C_CHECK(mpc.neural_scale(10000, 20) == 1.60f);

    // Rank 1: Parametric LUT exactness + inv_a consistency
    {
        MpcTable mpc_p;
        const MpcTable::ParamMid pm{1.35f, 0.75f, 4.20f, 0.34f, 0.38f, 1.05f};
        mpc_p.set_param_mid(pm);
        for (int ply = 0; ply <= 60; ++ply) {
            for (int d = MpcTable::kMinDepth; d <= MpcTable::kMaxDepth; ++d) {
                MpcEntry me{};
                P2C_CHECK(mpc_p.get_entry(ply, d, me));
                const int ds = eg_d2_shallow_depth(d);
                P2C_CHECK(me.sigma == MpcTable::eval_param_mid_units(pm, ply, d, ds));
                P2C_CHECK(me.inv_a == 1.0f / me.a);
                P2C_CHECK(mpc_p.mid_sigma_units(ply, d, 0) == MpcTable::eval_param_mid_units(pm, ply, d, 0));
                P2C_CHECK(mpc_p.mid_sigma_units(ply, d, ds) == me.sigma);
            }
        }
    }

    // Rank 1: Non-parametric CSV LUT exactness + dynamic LUT update on set_entry / set_mean_leaf_sigma
    P2C_CHECK(!mpc.has_param_mid());
    for (int ply = 0; ply <= 60; ++ply) {
        const int pb = std::clamp(ply / 10, 0, MpcTable::kNumBuckets - 1);
        MpcEntry e2{};
        P2C_CHECK(mpc.get_entry(ply, 2, e2));
        for (int d = MpcTable::kMinDepth; d <= 10; ++d) {
            MpcEntry me{};
            P2C_CHECK(mpc.get_entry(ply, d, me));
            P2C_CHECK(me.inv_a == 1.0f / me.a);
            const float ref_ds0 = std::max(64.0f, e2.sigma * std::sqrt(static_cast<float>(d) * 0.5f));
            P2C_CHECK(mpc.mid_sigma_units(ply, d, 0) == ref_ds0);
            P2C_CHECK(mpc.mid_sigma_units(ply, d, eg_d2_shallow_depth(d)) == me.sigma);
        }
        (void)pb;
    }
    mpc.set_entry(2, 4, MpcEntry{1.25f, 10.0f, 333.0f, true});
    mpc.set_mean_leaf_sigma(2, 777.0f);
    {
        MpcEntry me{};
        P2C_CHECK(mpc.get_entry(25, 4, me));
        P2C_CHECK(me.inv_a == 1.0f / 1.25f);
        P2C_CHECK(mpc.mid_sigma_units(25, 4, eg_d2_shallow_depth(4)) == 333.0f);
        P2C_CHECK(mpc.mid_sigma_units(25, MpcTable::kMaxDepth + 1, 1) == 777.0f);
    }

    std::printf("[PASS] eg_d2 8 pairs, CSV load, dyn-t, Neural-MPC scale & Rank1 LUT/inv_a tests\n");
}

static void test_abort_non_pollution() {
    // 1. Pre-aborted call must return SCORE_ABORT and write ZERO entries to empty TT
    {
        TranspositionTable empty_tt = TranspositionTable::with_buckets(1024);
        std::atomic<bool> pre_stop{true};
        AbortGuard guard{&pre_stop, false, {}, true};
        uint64_t nodes = 0; // (0 & 1023) == 0 triggers immediate check
        Board b = Board::initial();
        int sc = detail::solve_endgame_tt_abort(
            b.P, b.O, -64, 64, compute_parity(b.P, b.O), 20, empty_tt, 1, nodes, guard, 0
        );
        P2C_CHECK(sc == SCORE_ABORT);

        const TTBucket* buckets = empty_tt.data_ptr();
        for (size_t i = 0; i < empty_tt.num_buckets(); ++i) {
            for (int w = 0; w < 4; ++w) {
                P2C_CHECK((__atomic_load_n(&buckets[i].data[w], __ATOMIC_RELAXED) >> 63) == 0ULL);
            }
        }
    }

    // 2. Forced 1ms abort on 4-thread SearchEngine leaves zero SCORE_ABORT in TT
    {
        MpcTable mpc;
        P2C_CHECK(mpc.load_csv("data/mpc_default.csv"));
        TranspositionTable tt(4);
        SearchEngine<eval::MobilityEval> eng(tt, &mpc);
        SearchConfig cfg;
        cfg.max_depth = 30;
        cfg.time_limit_ms = 1;
        cfg.num_threads = 4;
        cfg.mpc_enabled = true;

        Board b = Board::initial();
        SearchResult res = eng.search(b.P, b.O, 0, cfg);
        P2C_CHECK(std::abs(res.score) <= SCORE_MAX);
        P2C_CHECK(res.best_move >= 0 && res.best_move < 64);
        P2C_CHECK(((bb::get_moves(b.P, b.O) >> res.best_move) & 1ULL) != 0ULL);
        verify_tt_integrity(tt);
    }

    std::printf("[PASS] SCORE_ABORT immediate propagation & TT non-pollution test\n");
}

static std::vector<std::pair<Board, int>> generate_fuzz_positions(size_t count) {
    std::vector<std::pair<Board, int>> out;
    out.reserve(count);
    SplitMix64 rng(0xF022123456789ABCULL);

    // Inject explicit single-pass and double-pass positions
    {
        uint64_t empty2 = (1ULL << 54) | (1ULL << 63);
        uint64_t O_pass = (1ULL << 61);
        uint64_t P_pass = (~empty2) ^ O_pass;
        out.push_back({Board{P_pass, O_pass}, 58});

        uint64_t empty4 = (1ULL << 63) | (1ULL << 62) | (1ULL << 55) | (1ULL << 54);
        uint64_t O_iso = (1ULL << 2);
        uint64_t X_iso = (~empty4) ^ O_iso;
        out.push_back({Board{X_iso, O_iso}, 56});
    }

    while (out.size() < count) {
        Board b = Board::initial();
        int ply = 0;
        int consec_pass = 0;
        while (out.size() < count) {
            if ((rng.next() & 3ULL) == 0ULL || ply >= 46) {
                out.push_back({b, ply});
            }
            if (b.empties() == 0 || consec_pass >= 2) break;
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
                ++ply;
            }
        }
    }
    return out;
}

static void test_4thread_fuzz_10000() {
    MpcTable mpc;
    P2C_CHECK(mpc.load_csv("data/mpc_default.csv"));

    TranspositionTable tt(16);
    SearchEngine<eval::MobilityEval> eng_mob(tt, &mpc);
    SearchEngine<eval::NullEval>     eng_null(tt, &mpc);

    const auto positions = generate_fuzz_positions(256);
    SplitMix64 rng(0x9988776655443322ULL);

    constexpr int kIterations = 10000;
    uint64_t total_nodes = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (int iter = 0; iter < kIterations; ++iter) {
        const auto& [b, ply] = positions[rng.next() % positions.size()];
        SearchConfig cfg;
        cfg.max_depth             = 60;
        cfg.endgame_exact_empties = 14;
        cfg.time_limit_ms         = 1 + static_cast<int>(rng.next() % 5ULL); // 1..5 ms
        cfg.num_threads           = 4;
        cfg.mpc_enabled           = (rng.next() & 1ULL) != 0ULL;
        cfg.mpc_dyn_t             = true;
        cfg.mpc_t_base            = 1.28f;

        SearchResult res = ((iter & 7) == 0)
                               ? eng_null.search(b.P, b.O, ply, cfg)
                               : eng_mob.search(b.P, b.O, ply, cfg);

        P2C_CHECK(std::abs(res.score) <= SCORE_MAX);
        total_nodes += res.nodes;

        uint64_t moves = bb::get_moves(b.P, b.O);
        if (moves == 0ULL) {
            if (bb::get_moves(b.O, b.P) == 0ULL) {
                P2C_CHECK(res.best_move == MOVE_NONE);
                P2C_CHECK(res.score == final_disc_diff(b.P, b.O) * SCORE_UNIT);
            } else {
                P2C_CHECK(res.best_move == MOVE_PASS);
            }
        } else {
            P2C_CHECK(res.best_move >= 0 && res.best_move < 64);
            P2C_CHECK(((moves >> res.best_move) & 1ULL) != 0ULL);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    verify_tt_integrity(tt);

    std::printf("[PASS] Layer 4 CI: 10,000 forced-timeout (1-5ms) 4-thread Lazy SMP fuzz iterations: "
                "0 crashes, 0 hangs, 0 TT corruptions (%.1f ms, total_nodes=%llu)\n",
                ms, static_cast<unsigned long long>(total_nodes));
}

struct FfoEntry {
    int id;
    std::string board64;
    char side;
    int expected_score;
};

static std::vector<FfoEntry> load_ffo_8() {
    std::ifstream ifs("data/ffo40_59.pos");
    P2C_CHECK(static_cast<bool>(ifs));
    std::vector<FfoEntry> out;
    std::string line, mv;
    while (std::getline(ifs, line) && out.size() < 8) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        FfoEntry e{};
        if (iss >> e.id >> e.board64 >> e.side >> e.expected_score >> mv) {
            out.push_back(e);
        }
    }
    P2C_CHECK(out.size() == 8);
    return out;
}

static void test_smp_ffo_40_47() {
    auto probs = load_ffo_8();
    TranspositionTable tt(128);

    std::printf("=== 4-Thread Lazy SMP Scaling on FFO #40-#47 (TT=128 MiB) ===\n");
    std::printf("  ID   Emp   Exp   1T_Time(ms)  4T_Time(ms)  Speedup   4T_Nodes       4T_MNPS\n");

    double sum_1t_ms = 0.0;
    double sum_4t_ms = 0.0;
    uint64_t sum_1t_nodes = 0;
    uint64_t sum_4t_nodes = 0;

    for (const auto& p : probs) {
        Board b = board_from_string(p.board64, p.side);
        int emp = b.empties();

        tt.clear();
        int bm1 = MOVE_NONE;
        uint64_t n1 = 0;
        auto t0 = std::chrono::steady_clock::now();
        int sc1 = solve_endgame_nws_smp(b.P, b.O, tt, 1, 1, bm1, n1, 0);
        auto t1 = std::chrono::steady_clock::now();
        double ms1 = std::chrono::duration<double, std::milli>(t1 - t0).count();
        P2C_CHECK(sc1 == p.expected_score);

        tt.clear();
        int bm4 = MOVE_NONE;
        uint64_t n4 = 0;
        auto t2 = std::chrono::steady_clock::now();
        int sc4 = solve_endgame_nws_smp(b.P, b.O, tt, 2, 4, bm4, n4, 0);
        auto t3 = std::chrono::steady_clock::now();
        double ms4 = std::chrono::duration<double, std::milli>(t3 - t2).count();
        P2C_CHECK(sc4 == p.expected_score);
        uint64_t legal = bb::get_moves(b.P, b.O);
        P2C_CHECK(bm4 >= 0 && bm4 < 64 && ((legal >> bm4) & 1ULL));

        double sp = (ms4 > 0.0) ? (ms1 / ms4) : 0.0;
        double mnps4 = (ms4 > 0.0) ? (static_cast<double>(n4) / (ms4 * 1000.0)) : 0.0;
        std::printf("  #%-2d   %2d   %+4d   %10.2f   %10.2f   %6.2fx  %12llu   %7.2f\n",
                    p.id, emp, p.expected_score, ms1, ms4, sp,
                    static_cast<unsigned long long>(n4), mnps4);
        std::fflush(stdout);

        sum_1t_ms += ms1;
        sum_4t_ms += ms4;
        sum_1t_nodes += n1;
        sum_4t_nodes += n4;
    }

    double total_sp = (sum_4t_ms > 0.0) ? (sum_1t_ms / sum_4t_ms) : 0.0;
    double total_mnps4 = (sum_4t_ms > 0.0) ? (static_cast<double>(sum_4t_nodes) / (sum_4t_ms * 1000.0)) : 0.0;
    std::printf("--------------------------------------------------------------------------------\n");
    std::printf("  TOTAL (8/8 PASS): 1T=%.2f s (%llu nodes) | 4T=%.2f s (%llu nodes, %.2f MNPS) | Speedup=%.2fx\n",
                sum_1t_ms / 1000.0, static_cast<unsigned long long>(sum_1t_nodes),
                sum_4t_ms / 1000.0, static_cast<unsigned long long>(sum_4t_nodes),
                total_mnps4, total_sp);
}

static Board find_position_at_empties(int target_empties, uint64_t seed) {
    SplitMix64 rng(seed);
    while (true) {
        Board b = Board::initial();
        while (true) {
            uint64_t moves = bb::get_moves(b.P, b.O);
            if (moves == 0ULL) {
                if (bb::get_moves(b.O, b.P) == 0ULL) break;
                b = apply_pass(b);
                continue;
            }
            if (b.empties() == target_empties) return b;
            if (b.empties() < target_empties) break;
            int cnt = bb::popcount(moves);
            int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
            uint64_t m = moves;
            for (int k = 0; k < pick; ++k) m &= m - 1;
            const int sq = bb::ctz(m);
            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
        }
    }
}

static void test_exact_endgame_trigger() {
    TranspositionTable tt(4);
    SearchEngine<eval::MobilityEval> eng(tt, nullptr);

    auto verify_case = [&](int target_empties, int max_depth, int endgame_exact, int threads) {
        const Board b = find_position_at_empties(target_empties,
                                                 0xE6A1E600ULL + static_cast<uint64_t>(target_empties * 17 + threads));
        int ab_bm = MOVE_NONE;
        const int exact_disc = solve_endgame_ab_root(b.P, b.O, ab_bm);

        tt.clear();
        SearchConfig cfg{};
        cfg.max_depth             = max_depth;
        cfg.endgame_exact_empties = endgame_exact;
        cfg.num_threads           = threads;
        cfg.mpc_enabled           = false;

        const SearchResult res = eng.search(b.P, b.O, 60 - target_empties, cfg);
        const uint64_t legal = bb::get_moves(b.P, b.O);
        P2C_CHECK(res.exact_endgame);
        P2C_CHECK(res.completed_depth == target_empties);
        P2C_CHECK(res.score == exact_disc * SCORE_UNIT);
        P2C_CHECK(res.best_move >= 0 && res.best_move < 64 && (((legal >> res.best_move) & 1ULL) != 0ULL));
    };

    // empties <= 12: direct jump without midgame warmup even when max_depth < empties
    verify_case(10, 5, 12, 1);
    verify_case(10, 5, 12, 4);
    // empties > 12: shallow warmup up to min(6, empties - 2) then direct jump to exact empties
    verify_case(14, 5, 14, 1);
    verify_case(14, 5, 14, 4);

    std::printf("[PASS] Exact endgame trigger regression (max_depth < empties <= endgame_exact_empties, 1T & 4T)\n");
}

static void test_shallow_endgame_and_local_tt_1000() {
    SplitMix64 rng(0xE5C1000FULL);
    TranspositionTable tt(4);
    int checked = 0;

    while (checked < 1000) {
        Board b = Board::initial();
        int consec_pass = 0;
        while (true) {
            int emp = b.empties();
            if (emp >= 1 && emp <= 8) {
                int exact = solve_minimax_naive(b.P, b.O);
                uint64_t nodes = 0;
                uint8_t parity = compute_parity(b.P, b.O);

                if (emp <= 4) {
                    int full_sc = detail::dispatch_last_le4(b.P, b.O, -65, 65, parity, emp, nodes);
                    P2C_CHECK(full_sc == exact);
                    int test = -62 + static_cast<int>((rng.next() % 64ULL) * 2ULL);
                    int nw_sc = detail::dispatch_last_le4(b.P, b.O, test - 1, test, parity, emp, nodes);
                    if (nw_sc >= test) P2C_CHECK(exact >= nw_sc);
                    else               P2C_CHECK(exact <= nw_sc);
                }

                tt.clear();
                int bm = MOVE_NONE;
                uint64_t nws_nodes = 0;
                int nws_sc = solve_endgame_nws(b.P, b.O, tt, 1, bm, nws_nodes, 0, nullptr, true);
                P2C_CHECK(nws_sc == exact);

                ++checked;
                if (checked >= 1000) break;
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
    std::printf("[PASS] shallow endgame & LocalEndgameTT 1,000-board exact minimax fuzz (1..8 empties)\n");
}


static void test_e13b_midgame_exact_p2core() {
    // Verify Phase E13-B (pv_tt_, 1-ply shallow MO at d>=9, PV-IID at d>=8, do_etc at d>=6,
    // adaptive Root Aspiration at d>=7) preserves exact non-MPC fixed-depth search score.
    auto w = std::make_shared<eval::P2CoreV3Eval::Weights>();
    SplitMix64 wrng(0xE13B5EED12345678ULL);
    for (int st = 0; st < eval::P2CoreV3Eval::kNumStages; ++st) {
        auto& tab = w->stages[static_cast<size_t>(st)];
        tab.linear_bias = static_cast<int32_t>(static_cast<int64_t>(wrng.next() % 129ULL) - 64);
        for (int k = 0; k < 13 * 59049; k += 17) {
            tab.w_i8[k] = static_cast<int8_t>(static_cast<int64_t>(wrng.next() % 17ULL) - 8);
        }
        for (int k = 0; k < 6561 + 19683 + 6561; k += 17) {
            tab.w_i16[k] = static_cast<int16_t>(static_cast<int64_t>(wrng.next() % 257ULL) - 128);
        }
    }
    eval::P2CoreV3Eval ev(w);

    // Generate 2 midgame boards around ply 20..24
    SplitMix64 brng(0xE13B0001CAFEBABEULL);
    TranspositionTable tt = TranspositionTable::with_buckets(16384);
    SearchEngine<eval::P2CoreV3Eval> eng(tt, nullptr, ev);

    for (int g = 0; g < 2; ++g) {
        Board b = Board::initial();
        int target_ply = 20 + g * 4;
        int ply = 0;
        for (int step = 0; step < target_ply; ++step) {
            uint64_t m = bb::get_moves(b.P, b.O);
            if (m == 0ULL) {
                if (bb::get_moves(b.O, b.P) == 0ULL) break;
                b = apply_pass(b);
                continue;
            }
            int cnt = bb::popcount(m);
            int pick = static_cast<int>(brng.next() % static_cast<uint64_t>(cnt));
            for (int k = 0; k < pick; ++k) m &= (m - 1);
            int sq = bb::ctz(m);
            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            ++ply;
        }
        if (bb::get_moves(b.P, b.O) == 0ULL) continue;

        // 1. Clean full-window single-depth search at d=9 (no aspiration)
        int clean_sc = 0;
        uint64_t clean_nodes = 0;
        bool ok = eng.search_single_depth_clean(b.P, b.O, ply, 9, clean_sc, clean_nodes);
        P2C_CHECK(ok);

        // 2. Full iterative deepening d=1..9 with adaptive Root Aspiration, pv_tt_, PV-IID, 1-ply MO
        tt.clear();
        SearchConfig cfg{};
        cfg.max_depth = 9;
        cfg.endgame_exact_empties = 0;
        cfg.endgame_mpc_empties = 0;
        cfg.num_threads = 1;
        cfg.mpc_enabled = false;
        cfg.disable_lmr = true;
        cfg.fast_gate = false;
        SearchResult res = eng.search(b.P, b.O, ply, cfg);
        P2C_CHECK(res.completed_depth == 9);
        P2C_CHECK(res.score == clean_sc);
        P2C_CHECK(res.best_move >= 0 && res.best_move < 64);
        P2C_CHECK(((bb::get_moves(b.P, b.O) >> res.best_move) & 1ULL) != 0ULL);
    }
    std::printf("[PASS] Phase E13-B P2Core d=9 non-MPC exact match (pv_tt_, 1-ply MO, PV-IID, adaptive Aspiration)\n");
}


static void test_e16a_endgame_helpers() {
    using namespace p2c::search::detail;
    uint64_t rng = 0xE16A000012345678ULL;
    auto next_u64 = [&]() -> uint64_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 2685821657736338717ULL;
    };

    // 1. bb::popcount_corners on 10,000 random bitboards (+ edge cases)
    const uint64_t kCornerMask = 0x8100000000000081ULL;
    for (int i = 0; i < 16; ++i) {
        uint64_t b = 0ULL;
        if (i & 1) b |= (1ULL << 0);
        if (i & 2) b |= (1ULL << 7);
        if (i & 4) b |= (1ULL << 56);
        if (i & 8) b |= (1ULL << 63);
        P2C_CHECK(bb::popcount_corners(b) == bb::popcount(b & kCornerMask));
    }
    for (int i = 0; i < 10000; ++i) {
        const uint64_t b = next_u64();
        P2C_CHECK(bb::popcount_corners(b) == bb::popcount(b & kCornerMask));
    }

    // 2. solve_1_nws on 10,000 random 1-empty boards (normal, pass, double-pass)
    auto oracle_solve_1 = [](uint64_t P, int pos) -> int {
        const uint64_t O = ~(P | (1ULL << pos));
        const int base = 2 * bb::popcount(P) - 64;
        const int p_flips = bb::count_last_flip_fast(P, pos);
        if (p_flips > 0) {
            return base + 2 * p_flips + 2;
        }
        const int o_flips = bb::count_last_flip_fast(O, pos);
        if (o_flips > 0) {
            return base - 2 * o_flips;
        }
        const int p_cnt = bb::popcount(P);
        const int o_cnt = 63 - p_cnt;
        if (p_cnt > o_cnt) return p_cnt - o_cnt + 1;
        if (p_cnt < o_cnt) return p_cnt - o_cnt - 1;
        return 0;
    };

    int tested_normal = 0, tested_pass = 0, tested_double_pass = 0;
    for (int i = 0; i < 10000; ++i) {
        const int pos = static_cast<int>(next_u64() & 63ULL);
        const uint64_t emp_bit = 1ULL << pos;
        uint64_t P = next_u64() & ~emp_bit;
        // Bias some cases toward sparse P, dense P, and monochromatic (double-pass) boards
        if ((i % 50) == 0) P = 0ULL;
        else if ((i % 50) == 1) P = ~emp_bit;
        else if ((i % 5) == 0) P &= next_u64() & next_u64();
        else if ((i % 5) == 1) P |= (next_u64() | next_u64()) & ~emp_bit;
        const uint64_t O = ~(P | emp_bit);
        const int pf = bb::count_last_flip_fast(P, pos);
        const int of = bb::count_last_flip_fast(O, pos);
        if (pf > 0) ++tested_normal;
        else if (of > 0) ++tested_pass;
        else ++tested_double_pass;

        const int exact = oracle_solve_1(P, pos);
        uint64_t nodes = 0;
        // Full-window exact check (solve_1_exact)
        const int sc_full = solve_1_exact(P, pos, nodes);
        P2C_CHECK(sc_full == exact);
        // NWS fail-soft soundness checks around exact score (solve_1_nws)
        for (int delta : {-2, -1, 0, 1}) {
            const int alpha = exact + delta;
            const int sc_nws = solve_1_nws(P, alpha, pos, nodes);
            if (sc_nws <= alpha) {
                P2C_CHECK(exact <= sc_nws && sc_nws <= alpha);
            } else {
                P2C_CHECK(alpha < sc_nws && sc_nws <= exact);
            }
        }
    }
    P2C_CHECK(tested_normal > 1000 && tested_pass > 1000 && tested_double_pass > 100);

    // 3. decode_qcnt_masks across all 495 partitions of 0..8 empties + remove_empty_64 / find_empty_idx_64
    int partition_count = 0;
    for (int q0 = 0; q0 <= 8; ++q0) {
        for (int q1 = 0; q0 + q1 <= 8; ++q1) {
            for (int q2 = 0; q0 + q1 + q2 <= 8; ++q2) {
                for (int q3 = 0; q0 + q1 + q2 + q3 <= 8; ++q3) {
                    ++partition_count;
                    const uint32_t qcnt = static_cast<uint32_t>(q0)
                                        | (static_cast<uint32_t>(q1) << 4)
                                        | (static_cast<uint32_t>(q2) << 8)
                                        | (static_cast<uint32_t>(q3) << 12);
                    uint32_t odd_m = 0u, lone_m = 0u;
                    decode_qcnt_masks(qcnt, odd_m, lone_m);
                    const uint32_t exp_odd = static_cast<uint32_t>(
                        ((q0 & 1) << 0) | ((q1 & 1) << 1) | ((q2 & 1) << 2) | ((q3 & 1) << 3));
                    const uint32_t exp_lone = static_cast<uint32_t>(
                        ((q0 == 1 ? 1 : 0) << 0) | ((q1 == 1 ? 1 : 0) << 1) |
                        ((q2 == 1 ? 1 : 0) << 2) | ((q3 == 1 ? 1 : 0) << 3));
                    P2C_CHECK(odd_m == exp_odd);
                    P2C_CHECK(lone_m == exp_lone);
                }
            }
        }
    }
    P2C_CHECK(partition_count == 495);

    // Random build_empties_64 + find_empty_idx_64 + remove_empty_64 sequence down to 0
    for (int t = 0; t < 2000; ++t) {
        const int n_init = 1 + static_cast<int>(next_u64() % 8ULL);
        uint64_t emp_mask = 0ULL;
        while (bb::popcount(emp_mask) < n_init) {
            emp_mask |= (1ULL << (next_u64() & 63ULL));
        }
        uint64_t el = 0ULL;
        uint32_t qcnt = 0u;
        build_empties_64(emp_mask, el, qcnt);

        std::vector<int> vec;
        for (int i = 0; i < n_init; ++i) {
            vec.push_back(static_cast<int>((el >> (i * 8)) & 0xFFu));
        }
        // Verify sorted by EG_SQUARE_VALUE descending and exact bitmask match
        uint64_t recon = 0ULL;
        int q_exp[4] = {0, 0, 0, 0};
        for (int i = 0; i < n_init; ++i) {
            recon |= (1ULL << vec[i]);
            ++q_exp[QUADRANT_ID[vec[i]]];
            if (i > 0) P2C_CHECK(EG_SQUARE_VALUE[vec[i - 1]] >= EG_SQUARE_VALUE[vec[i]]);
        }
        P2C_CHECK(recon == emp_mask);
        const uint32_t exp_qcnt = static_cast<uint32_t>(q_exp[0])
                                | (static_cast<uint32_t>(q_exp[1]) << 4)
                                | (static_cast<uint32_t>(q_exp[2]) << 8)
                                | (static_cast<uint32_t>(q_exp[3]) << 12);
        P2C_CHECK(qcnt == exp_qcnt);

        while (!vec.empty()) {
            const int pick = static_cast<int>(next_u64() % vec.size());
            const int sq = vec[pick];
            const int found_idx = find_empty_idx_64(el, sq);
            P2C_CHECK(found_idx == pick);
            el = remove_empty_64(el, found_idx);
            qcnt -= QUADRANT_DEC[sq];
            --q_exp[QUADRANT_ID[sq]];
            vec.erase(vec.begin() + pick);

            for (size_t i = 0; i < vec.size(); ++i) {
                P2C_CHECK(static_cast<int>((el >> (i * 8)) & 0xFFu) == vec[i]);
            }
            const uint32_t cur_exp_qcnt = static_cast<uint32_t>(q_exp[0])
                                        | (static_cast<uint32_t>(q_exp[1]) << 4)
                                        | (static_cast<uint32_t>(q_exp[2]) << 8)
                                        | (static_cast<uint32_t>(q_exp[3]) << 12);
            P2C_CHECK(qcnt == cur_exp_qcnt);
            uint32_t om = 0u, lm = 0u;
            decode_qcnt_masks(qcnt, om, lm);
            for (int q = 0; q < 4; ++q) {
                P2C_CHECK(((om >> q) & 1u) == static_cast<uint32_t>(q_exp[q] & 1));
                P2C_CHECK(((lm >> q) & 1u) == static_cast<uint32_t>(q_exp[q] == 1 ? 1 : 0));
            }
        }
    }

    // 4. LocalEndgameTT 5..6e probe56/store56, 7e, 8..10e 2-way + sec_m, key==0 normalization & killers
    {
        auto ltt_ptr = std::make_unique<p2c::search::LocalEndgameTT>();
        auto& ltt = *ltt_ptr;
        int lo = 0, hi = 0;
        uint8_t bm = p2c::MOVE_NONE;
        uint8_t sm = p2c::MOVE_NONE;

        // Same bucket idx (bits 1..10 identical) for 3 distinct non-exact keys at 8e
        const uint64_t k1 = (1ULL << 16) | 0x2Au;
        const uint64_t k2 = (2ULL << 16) | 0x2Au;
        const uint64_t k3 = (3ULL << 16) | 0x2Au;
        ltt.store(k1, 8, 2, 65, 10);
        ltt.store(k2, 8, -65, -4, 11);
        // Both way[0] and way[1] must be populated and hit
        P2C_CHECK(ltt.probe(k1, 8, lo, hi, bm) && lo == 2 && hi == 65 && bm == 10);
        P2C_CHECK(ltt.probe(k2, 8, lo, hi, bm) && lo == -65 && hi == -4 && bm == 11);

        // 8e 6-arg probe(..., sec_m) after upgrading best_move on k1
        ltt.store(k1, 8, 4, 65, 15);
        P2C_CHECK(ltt.probe(k1, 8, lo, hi, bm, sm) && lo == 4 && hi == 65 && bm == 15 && sm == 10);

        // 3rd non-exact key evicts older way[1] via LRU shift (k1 kept in way[1], k3 in way[0])
        ltt.store(k3, 8, 6, 65, 12);
        P2C_CHECK(ltt.probe(k3, 8, lo, hi, bm) && lo == 6 && hi == 65 && bm == 12);
        P2C_CHECK(ltt.probe(k1, 8, lo, hi, bm) && lo == 4 && hi == 65 && bm == 15);
        P2C_CHECK(!ltt.probe(k2, 8, lo, hi, bm));

        // Exact entry protection: upgrade k1 to exact, then store k2 -> k3 (non-exact) evicted, k1 preserved
        ltt.store(k1, 8, 4, 4, 15);
        ltt.store(k2, 8, -65, -4, 11);
        P2C_CHECK(ltt.probe(k1, 8, lo, hi, bm) && lo == 4 && hi == 4);
        P2C_CHECK(ltt.probe(k2, 8, lo, hi, bm) && lo == -65 && hi == -4);
        P2C_CHECK(!ltt.probe(k3, 8, lo, hi, bm));

        // Phase E21-B: 5e / 6e probe56 & store56 (bound merge, always-replace, key==0 normalization)
        for (int emp56 : {5, 6}) {
            const uint64_t ka = (1ULL << 20) | 0x12Cu;
            const uint64_t kb = (2ULL << 20) | 0x12Cu; // same 12-bit idx56
            ltt.store56(ka, emp56, -4, 65, 22);
            P2C_CHECK(ltt.probe56(ka, emp56, lo, hi, bm) && lo == -4 && hi == 65 && bm == 22);
            // Bound merge on same key + best_move preservation on fail-low
            ltt.store56(ka, emp56, -65, 2, 23);
            P2C_CHECK(ltt.probe56(ka, emp56, lo, hi, bm) && lo == -4 && hi == 2 && bm == 22);
            // Always-replace on colliding key
            ltt.store56(kb, emp56, 6, 6, 24);
            P2C_CHECK(ltt.probe56(kb, emp56, lo, hi, bm) && lo == 6 && hi == 6 && bm == 24);
            P2C_CHECK(!ltt.probe56(ka, emp56, lo, hi, bm));
            // key == 0ULL normalization
            ltt.store56(0ULL, emp56, -2, -2, 25);
            P2C_CHECK(ltt.probe56(0ULL, emp56, lo, hi, bm) && lo == -2 && hi == -2 && bm == 25);
        }

        // key == 0ULL normalization at 7e and 9e
        ltt.store(0ULL, 7, 4, 4, 20);
        P2C_CHECK(ltt.probe(0ULL, 7, lo, hi, bm) && lo == 4 && hi == 4 && bm == 20);
        ltt.store(0ULL, 9, -2, 65, 21);
        P2C_CHECK(ltt.probe(0ULL, 9, lo, hi, bm) && lo == -2 && hi == 65 && bm == 21);

        // Phase E22-B: LocalEndgameTT dual-mode compact (80 KiB) vs full (288 KiB) boundary safety
        {
            P2C_CHECK(!ltt.is_compact());
            ltt.clear();
            ltt.set_compact_mode(true);
            P2C_CHECK(ltt.is_compact());
            // Compact masks: mask56_=1023, mask7_=1023, mask810_=511
            // Keys differing only at bit 11 (idx diff = 1024) collide in compact 5e/6e/7e, distinct in full
            const uint64_t kc0 = (0ULL << 11) | 0x2Au;
            const uint64_t kc1 = (1ULL << 11) | 0x2Au;
            for (int e56 : {5, 6}) {
                ltt.store56(kc0, e56, -4, 65, 12);
                P2C_CHECK(ltt.probe56(kc0, e56, lo, hi, bm) && lo == -4 && hi == 65 && bm == 12);
                ltt.store56(kc1, e56, 2, 2, 13);
                P2C_CHECK(ltt.probe56(kc1, e56, lo, hi, bm) && lo == 2 && hi == 2 && bm == 13);
                P2C_CHECK(!ltt.probe56(kc0, e56, lo, hi, bm));
            }
            ltt.store(kc0, 7, -6, 65, 14);
            ltt.store(kc1, 7, 4, 4, 15);
            P2C_CHECK(ltt.probe(kc1, 7, lo, hi, bm) && lo == 4 && hi == 4 && bm == 15);
            P2C_CHECK(!ltt.probe(kc0, 7, lo, hi, bm));

            // 8..10e compact mask810_=511: keys differing at bit 10 (idx diff = 512) share bucket (2-way)
            const uint64_t k8a = (0ULL << 10) | 0x1Eu;
            const uint64_t k8b = (1ULL << 10) | 0x1Eu;
            const uint64_t k8c = (2ULL << 10) | 0x1Eu;
            ltt.store(k8a, 8, 2, 65, 20);
            ltt.store(k8b, 8, -65, -2, 21);
            P2C_CHECK(ltt.probe(k8a, 8, lo, hi, bm) && lo == 2 && bm == 20);
            P2C_CHECK(ltt.probe(k8b, 8, lo, hi, bm) && hi == -2 && bm == 21);
            ltt.store(k8c, 8, 6, 65, 22);
            P2C_CHECK(ltt.probe(k8c, 8, lo, hi, bm) && lo == 6 && bm == 22);

            // Switch back to full mode (288 KiB)
            ltt.set_compact_mode(false);
            P2C_CHECK(!ltt.is_compact());
            ltt.clear();
            ltt.store56(kc0, 6, -4, 65, 12);
            ltt.store56(kc1, 6, 2, 2, 13);
            P2C_CHECK(ltt.probe56(kc0, 6, lo, hi, bm) && lo == -4 && bm == 12);
            P2C_CHECK(ltt.probe56(kc1, 6, lo, hi, bm) && lo == 2 && bm == 13);
        }

        // Phase E22-B: 500-board exact minimax fuzz (1..8 empties) with compact LocalEndgameTT enabled
        {
            SplitMix64 crng(0xE22BC099ULL);
            TranspositionTable ctt(4);
            ltt.clear();
            ltt.set_compact_mode(true);
            AbortGuard no_abort{};
            int c_checked = 0;
            while (c_checked < 500) {
                Board b = Board::initial();
                int consec_pass = 0;
                while (true) {
                    const int emp = b.empties();
                    if (emp >= 1 && emp <= 8) {
                        const int exact = solve_minimax_naive(b.P, b.O);
                        uint64_t cnodes = 0;
                        const uint8_t par = compute_parity(b.P, b.O);
                        const int sc_full = detail::solve_endgame_tt_abort<true>(
                            b.P, b.O, -65, 65, par, emp, ctt, 1, cnodes, no_abort, 0, &ltt);
                        P2C_CHECK(sc_full == exact);
                        const int test = -62 + static_cast<int>((crng.next() % 64ULL) * 2ULL);
                        const int sc_nws = detail::solve_endgame_tt_abort<true>(
                            b.P, b.O, test - 1, test, par, emp, ctt, 1, cnodes, no_abort, 0, &ltt);
                        if (sc_nws >= test) P2C_CHECK(exact >= sc_nws);
                        else                P2C_CHECK(exact <= sc_nws);
                        ++c_checked;
                        if (c_checked >= 500) break;
                    }
                    if (emp == 0 || consec_pass >= 2) break;
                    uint64_t m = bb::get_moves(b.P, b.O);
                    if (m == 0ULL) {
                        b = apply_pass(b);
                        ++consec_pass;
                    } else {
                        consec_pass = 0;
                        const int cnt = bb::popcount(m);
                        const int pick = static_cast<int>(crng.next() % static_cast<uint64_t>(cnt));
                        for (int k = 0; k < pick; ++k) m &= (m - 1);
                        const int sq = bb::ctz(m);
                        b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                    }
                }
            }
            ltt.set_compact_mode(false);
        }

        // Phase E21-B: Endgame killers (11..31e)
        P2C_CHECK(ltt.killer0(15) == p2c::MOVE_NONE && ltt.killer1(15) == p2c::MOVE_NONE);
        P2C_CHECK(ltt.killer0(10) == p2c::MOVE_NONE && ltt.killer0(32) == p2c::MOVE_NONE);
        ltt.record_killer(15, 19);
        P2C_CHECK(ltt.killer0(15) == 19 && ltt.killer1(15) == p2c::MOVE_NONE);
        ltt.record_killer(15, 19); // duplicate ignored
        P2C_CHECK(ltt.killer0(15) == 19 && ltt.killer1(15) == p2c::MOVE_NONE);
        ltt.record_killer(15, 26);
        P2C_CHECK(ltt.killer0(15) == 26 && ltt.killer1(15) == 19);
        ltt.record_killer(10, 5); // out of range ignored
        P2C_CHECK(ltt.killer0(10) == p2c::MOVE_NONE);
    }

    std::printf("[PASS] Phase E16-A endgame helpers (popcount_corners, solve_1_nws, EmptiesList64/qcnt16, LocalTT 2-way)\n");
}

static void test_e16b_egmo3_endgame_exact() {
    // Verify 100% bit-exact endgame disc diff with EGMO3 (1-stage & 2-parity),
    // covering 15e->14e transition, 20..21e top-4 1-ply MO refinement, and warmup_endgame_tt.
    auto make_rand_v3 = [](int stages, uint64_t seed) {
        auto mo = std::make_shared<p2c::eval::EndgameMoEval>();
        mo->init_v3(stages);
        const auto& cmap = p2c::eval::EndgameMoEval::tables_v3().canon_map;
        uint64_t rng = seed;
        auto nxt = [&]() -> uint64_t {
            uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        mo->bias_v3[0] = static_cast<int32_t>(nxt() % 17u) - 8;
        mo->bias_v3[1] = static_cast<int32_t>(nxt() % 17u) - 8;
        for (int st = 0; st < stages; ++st) {
            int8_t* wp = mo->weights_v3.data() + static_cast<size_t>(st) * p2c::eval::EndgameMoEval::kV3NumStates;
            for (int s = 0; s < p2c::eval::EndgameMoEval::kV3NumStates; ++s) {
                if (cmap[static_cast<size_t>(s)] == static_cast<uint32_t>(s)) {
                    wp[s] = static_cast<int8_t>(static_cast<int>(nxt() % 65u) - 32);
                }
            }
        }
        mo->symmetrize();
        mo->loaded = true;
        return mo;
    };

    auto mo_v3_1s = make_rand_v3(1, 0xE16B0001ULL);
    auto mo_v3_2s = make_rand_v3(2, 0xE16B0002ULL);

    TranspositionTable tt_ref(16), tt_v3(16);
    auto ltt_ref_ptr = std::make_unique<LocalEndgameTT>();
    auto ltt_v3_ptr  = std::make_unique<LocalEndgameTT>();
    LocalEndgameTT& ltt_ref = *ltt_ref_ptr;
    LocalEndgameTT& ltt_v3  = *ltt_v3_ptr;
    std::atomic<bool> stop_flag{false};
    p2c::search::AbortGuard abort{};
    abort.stop = &stop_flag;

    // Generate random endgame positions at empties in [15, 21] (including 20e & 21e for top-4 1-ply path)
    uint64_t rng = 0xE16B55551234ULL;
    auto nxt = [&]() -> uint64_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 2685821657736338717ULL;
    };

    int checked_pos = 0;
    const int target_empties[] = {15, 16, 17, 18, 19, 20, 21};
    for (int emp_target : target_empties) {
        int found = 0;
        for (int attempt = 0; attempt < 200 && found < 2; ++attempt) {
            Board b = Board::initial();
            int consec_pass = 0;
            while (64 - bb::popcount(b.P | b.O) > emp_target && consec_pass < 2) {
                uint64_t m = bb::get_moves(b.P, b.O);
                if (m == 0ULL) {
                    b = apply_pass(b);
                    ++consec_pass;
                    continue;
                }
                consec_pass = 0;
                const int cnt = bb::popcount(m);
                int pick = static_cast<int>(nxt() % static_cast<uint64_t>(cnt));
                for (int k = 0; k < pick; ++k) m &= (m - 1);
                const int sq = bb::ctz(m);
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            }
            const int emp = 64 - bb::popcount(b.P | b.O);
            if (emp != emp_target || bb::get_moves(b.P, b.O) == 0ULL) continue;
            const uint8_t par = p2c::compute_parity(b.P, b.O);

            // Reference exact score (no MO)
            tt_ref.clear();
            ltt_ref.clear();
            uint64_t n_ref = 0;
            int bm_ref = MOVE_NONE;
            const int exact_ref = p2c::search::detail::solve_endgame_root_window_abort<true>(
                b.P, b.O, -64, 64, par, emp, tt_ref, 1, bm_ref, n_ref, abort, 0, &ltt_ref, nullptr
            );

            // EGMO3 1-stage + warmup_endgame_tt
            tt_v3.clear();
            ltt_v3.clear();
            uint64_t n_v3 = 0;
            if (emp >= 18) {
                (void)p2c::search::detail::warmup_endgame_tt<true>(
                    b.P, b.O, 3, -SCORE_MAX, SCORE_MAX, emp, tt_v3, 1, n_v3, mo_v3_1s.get()
                );
            }
            int bm_1s = MOVE_NONE;
            const int exact_1s = p2c::search::detail::solve_endgame_root_window_abort<true>(
                b.P, b.O, -64, 64, par, emp, tt_v3, 1, bm_1s, n_v3, abort, 0, &ltt_v3, mo_v3_1s.get()
            );
            P2C_CHECK(exact_1s == exact_ref);
            P2C_CHECK(bm_1s >= 0 && bm_1s < 64 && (((bb::get_moves(b.P, b.O) >> bm_1s) & 1ULL) != 0ULL));

            // EGMO3 2-parity (direct solve_endgame_tt_abort entry)
            tt_v3.clear();
            ltt_v3.clear();
            uint64_t n_2s = 0;
            const int exact_2s = p2c::search::detail::solve_endgame_tt_abort<true>(
                b.P, b.O, -64, 64, par, emp, tt_v3, 1, n_2s, abort, 0, &ltt_v3, mo_v3_2s.get()
            );
            P2C_CHECK(exact_2s == exact_ref);

            ++found;
            ++checked_pos;
        }
    }
    P2C_CHECK(checked_pos >= 12);
    std::printf("[PASS] Phase E16-B EGMO3 bit-exact endgame solver (%d pos across 15e..21e, 1-stage + 2-parity + warmup)\n",
                checked_pos);
}

static void test_pre_e26_search_regressions() {
    // 1. MPC rounding-boundary condition: sc < probe_b must NOT beta-cutoff even if predict_score(me, sc) >= bound_b
    {
        MpcEntry me{};
        me.valid = true;
        me.a     = 1.0f;
        me.b     = 0.6f;
        me.inv_a = 1.0f;
        me.sigma = 10.0f;
        const int bound_b = 100;
        const int probe_b = static_cast<int>(std::ceil((static_cast<float>(bound_b) - me.b) * me.inv_a));
        const int sc_fl   = probe_b - 1; // fail-low on shallow search
        P2C_CHECK(MpcTable::predict_score(me, sc_fl) >= bound_b);
        P2C_CHECK(!(sc_fl >= probe_b && MpcTable::predict_score(me, sc_fl) >= bound_b));

        me.b = -0.6f;
        const int bound_a = -100;
        const int probe_a = static_cast<int>(std::floor((static_cast<float>(bound_a) - me.b) * me.inv_a));
        const int sc_fh   = probe_a + 1; // fail-high on shallow search
        P2C_CHECK(MpcTable::predict_score(me, sc_fh) <= bound_a);
        P2C_CHECK(!(sc_fh <= probe_a && MpcTable::predict_score(me, sc_fh) <= bound_a));
    }

    // 2. pvs_depth1_nws (2-ply search, empties 22..31) forced pass at grandchild when d1_skip_moves_empties == 41
    {
        auto w_v3 = std::make_shared<p2c::eval::P2CoreV3Eval::Weights>(60);
        SplitMix64 vrng(0xE2600001ULL);
        for (int st = 0; st < 60; ++st) {
            auto& tab = w_v3->stages[static_cast<size_t>(st)];
            for (int i = 0; i < p2c::eval::P2CoreV3Eval::kV3NumI8States; ++i) {
                tab.w_i8[i] = static_cast<int8_t>(static_cast<int64_t>(vrng.next() % 33ULL) - 16);
            }
            for (int i = 0; i < p2c::eval::P2CoreV3Eval::kV3NumI16States; ++i) {
                tab.w_i16[i] = static_cast<int16_t>(static_cast<int64_t>(vrng.next() % 257ULL) - 128);
            }
        }
        w_v3->symmetrize();
        p2c::eval::P2CoreV3Eval ev_v3(w_v3, false, false);

        Board parent{};
        int parent_ply = 0;
        bool found_fp = false;
        SplitMix64 brng(0xF02CED01ULL);
        for (int g = 0; g < 8000 && !found_fp; ++g) {
            Board b = Board::initial();
            int ply = 0, consec = 0;
            while (consec < 2) {
                const uint64_t mv = bb::get_moves(b.P, b.O);
                if (!mv) {
                    if (!bb::get_moves(b.O, b.P)) break;
                    b = apply_pass(b);
                    ++consec;
                    continue;
                }
                consec = 0;
                const int emp = b.empties();
                if (emp >= 22 && emp <= 31 && bb::popcount(mv) >= 2) {
                    uint64_t t1 = mv;
                    while (t1 && !found_fp) {
                        const int sq1 = bb::ctz(t1);
                        t1 &= (t1 - 1);
                        const uint64_t fl1 = bb::calc_flip(b.P, b.O, sq1);
                        const uint64_t cP  = b.O ^ fl1;
                        const uint64_t cO  = b.P ^ fl1 ^ (1ULL << sq1);
                        if (cP == 0ULL) continue;
                        uint64_t cm = bb::get_moves(cP, cO);
                        while (cm) {
                            const int sq2 = bb::ctz(cm);
                            cm &= (cm - 1);
                            const uint64_t fl2 = bb::calc_flip(cP, cO, sq2);
                            const uint64_t gcP = cO ^ fl2;
                            const uint64_t gcO = cP ^ fl2 ^ (1ULL << sq2);
                            if (gcP != 0ULL && bb::get_moves(gcP, gcO) == 0ULL && bb::get_moves(gcO, gcP) != 0ULL) {
                                parent = b;
                                parent_ply = ply;
                                found_fp = true;
                                break;
                            }
                        }
                    }
                    if (found_fp) break;
                }
                const int cnt = bb::popcount(mv);
                int pick = static_cast<int>(brng.next() % static_cast<uint64_t>(cnt));
                uint64_t m = mv;
                for (int k = 0; k < pick; ++k) m &= (m - 1);
                const int sq = bb::ctz(m);
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                ++ply;
            }
        }
        P2C_CHECK(found_fp);

        // Exact 1-ply minimax helper (matches pvs at depth == 1 including forced pass / double-pass terminal)
        auto eval_1ply_ref = [&](uint64_t cP, uint64_t cO, int cply) -> int {
            auto leaf_eval = [&](uint64_t lP, uint64_t lO, int lply) -> int {
                const uint64_t lm = bb::get_moves(lP, lO);
                if (lm == 0ULL) {
                    const uint64_t bm = bb::get_moves(lO, lP);
                    return (bm == 0ULL)
                        ? (final_disc_diff(lP, lO) * SCORE_UNIT)
                        : -static_cast<int>(ev_v3.evaluate_stateless(lO, lP, lply).score);
                }
                return static_cast<int>(ev_v3.evaluate_stateless(lP, lO, lply).score);
            };
            uint64_t cm = bb::get_moves(cP, cO);
            if (cm == 0ULL) {
                const uint64_t bm = bb::get_moves(cO, cP);
                if (bm == 0ULL) return final_disc_diff(cP, cO) * SCORE_UNIT;
                int opp_best = -SCORE_INF;
                uint64_t m = bm;
                while (m) {
                    const int sq = bb::ctz(m);
                    m &= (m - 1);
                    const uint64_t fl = bb::calc_flip(cO, cP, sq);
                    const uint64_t gcP = cP ^ fl;
                    const int sc = (gcP == 0ULL)
                        ? SCORE_MAX
                        : -leaf_eval(gcP, cO ^ fl ^ (1ULL << sq), cply + 1);
                    if (sc > opp_best) opp_best = sc;
                }
                return -opp_best;
            }
            int best1 = -SCORE_INF;
            while (cm) {
                const int sq = bb::ctz(cm);
                cm &= (cm - 1);
                const uint64_t fl = bb::calc_flip(cP, cO, sq);
                const uint64_t gcP = cO ^ fl;
                const int sc = (gcP == 0ULL)
                    ? SCORE_MAX
                    : -leaf_eval(gcP, cP ^ fl ^ (1ULL << sq), cply + 1);
                if (sc > best1) best1 = sc;
            }
            return best1;
        };

        int ref_best2 = -SCORE_INF;
        uint64_t mv = bb::get_moves(parent.P, parent.O);
        while (mv) {
            const int sq = bb::ctz(mv);
            mv &= (mv - 1);
            const uint64_t fl = bb::calc_flip(parent.P, parent.O, sq);
            const uint64_t cP = parent.O ^ fl;
            const int sc = (cP == 0ULL)
                ? SCORE_MAX
                : -eval_1ply_ref(cP, parent.P ^ fl ^ (1ULL << sq), parent_ply + 1);
            if (sc > ref_best2) ref_best2 = sc;
        }

        TranspositionTable tt = TranspositionTable::with_buckets(1024);
        SearchEngine<p2c::eval::P2CoreV3Eval> eng(tt, nullptr, ev_v3);
        SearchConfig cfg{};
        cfg.max_depth = 2;
        cfg.num_threads = 1;
        cfg.mpc_enabled = false;
        cfg.endgame_exact_empties = 0;
        cfg.d1_skip_moves_empties = 41;
        const auto sr41 = eng.search(parent.P, parent.O, parent_ply, cfg);
        P2C_CHECK(sr41.score == ref_best2);

        // Verify d1_skip_moves_empties = 20 also completes cleanly and KV clamp reaches 60
        tt.clear();
        cfg.d1_skip_moves_empties = 20;
        const auto sr20 = eng.search(parent.P, parent.O, parent_ply, cfg);
        P2C_CHECK(std::abs(sr20.score) <= SCORE_MAX);
        P2C_CHECK(p2c::search::apply_search_param_kv(cfg, "d1_skip_moves_empties", 45.0));
        P2C_CHECK(cfg.d1_skip_moves_empties == 45);
    }

    // 3. History gravity malus: negative update works and prevents +96 monotonic saturation
    {
        p2c::search::detail::ThreadState ts{};
        ts.update_history(0, 19, 8, false);
        P2C_CHECK(ts.history[0][19] < 0);
        for (int i = 0; i < 20; ++i) ts.update_history(0, 19, 12, true);
        P2C_CHECK(ts.history[0][19] == 96);
        ts.update_history(0, 19, 12, false);
        P2C_CHECK(ts.history[0][19] < 96);
    }

    // 4. solve_endgame_no_tt_abort at empties == 13 (no stack overflow, matches tt solver)
    {
        SplitMix64 rng(0x131313ULL);
        Board b13{};
        bool found13 = false;
        for (int g = 0; g < 2000 && !found13; ++g) {
            Board b = Board::initial();
            int consec = 0;
            while (consec < 2) {
                const uint64_t mv = bb::get_moves(b.P, b.O);
                if (!mv) {
                    if (!bb::get_moves(b.O, b.P)) break;
                    b = apply_pass(b);
                    ++consec;
                    continue;
                }
                consec = 0;
                if (b.empties() == 13 && bb::popcount(mv) >= 12) {
                    b13 = b;
                    found13 = true;
                    break;
                }
                if (b.empties() < 13) break;
                const int cnt = bb::popcount(mv);
                int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
                uint64_t m = mv;
                for (int k = 0; k < pick; ++k) m &= (m - 1);
                const int sq = bb::ctz(m);
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            }
        }
        P2C_CHECK(found13);
        p2c::search::AbortGuard abort_guard{};
        uint64_t nodes_no_tt = 0, nodes_tt = 0;
        const uint8_t par = compute_parity(b13.P, b13.O);
        const int sc_no_tt = p2c::search::detail::solve_endgame_no_tt_abort(
            b13.P, b13.O, -64, 64, par, 13, nodes_no_tt, abort_guard);
        TranspositionTable tt = TranspositionTable::with_buckets(4096);
        const int sc_tt = p2c::search::detail::solve_endgame_tt_abort<true>(
            b13.P, b13.O, -64, 64, par, 13, tt, 1, nodes_tt, abort_guard);
        P2C_CHECK(sc_no_tt == sc_tt);
    }

    std::printf("[PASS] Pre-E26 search regressions (MPC rounding guard, d1 forced pass, history gravity, no-TT 13e)\n");
}

static void test_e33a_endgame_exact_integrity() {
    SplitMix64 rng(0xE33A1016ULL);
    p2c::search::AbortGuard abort_guard{};
    TranspositionTable tt = TranspositionTable::with_buckets(16384);
    p2c::search::LocalEndgameTT local_tt;

    int tested = 0;
    for (int trial = 0; trial < 30; ++trial) {
        const int target_emp = 10 + (trial % 7); // 10e..16e (30 positions)
        Board b{};
        bool found = false;
        for (int attempt = 0; attempt < 256 && !found; ++attempt) {
            Board cur = Board::initial();
            int consec_pass = 0;
            while (cur.empties() > target_emp && consec_pass < 2) {
                uint64_t mv = bb::get_moves(cur.P, cur.O);
                if (mv == 0ULL) {
                    cur = apply_pass(cur);
                    ++consec_pass;
                    continue;
                }
                consec_pass = 0;
                const int cnt = bb::popcount(mv);
                int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
                uint64_t m = mv;
                for (int k = 0; k < pick; ++k) m &= (m - 1);
                const int sq = bb::ctz(m);
                cur = apply_move(cur, sq, bb::calc_flip(cur.P, cur.O, sq));
            }
            if (cur.empties() == target_emp && bb::get_moves(cur.P, cur.O) != 0ULL) {
                b = cur;
                found = true;
            }
        }
        P2C_CHECK(found);

        const uint8_t par = compute_parity(b.P, b.O);
        uint64_t n_nott = 0, n_tt_st = 0, n_tt_mt = 0;
        const int sc_nott = p2c::search::detail::solve_endgame_no_tt_abort(
            b.P, b.O, -64, 64, par, target_emp, n_nott, abort_guard);

        tt.clear();
        local_tt.clear();
        const int sc_tt_st = p2c::search::detail::solve_endgame_tt_abort<true>(
            b.P, b.O, -64, 64, par, target_emp, tt, 1, n_tt_st, abort_guard, 0, &local_tt);
        // Second call with populated TT exercises tt_m1 / tt_m2 pre-ETC path
        const int sc_tt_st2 = p2c::search::detail::solve_endgame_tt_abort<true>(
            b.P, b.O, -64, 64, par, target_emp, tt, 1, n_tt_st, abort_guard, 0, &local_tt);

        tt.clear();
        local_tt.clear();
        const int sc_tt_mt = p2c::search::detail::solve_endgame_tt_abort<false>(
            b.P, b.O, -64, 64, par, target_emp, tt, 1, n_tt_mt, abort_guard, 0, &local_tt);

        P2C_CHECK(sc_tt_st == sc_nott);
        P2C_CHECK(sc_tt_st2 == sc_nott);
        P2C_CHECK(sc_tt_mt == sc_nott);
        ++tested;
    }
    P2C_CHECK(tested == 30);

    // E33-B: 20 random 5e..9e positions exercising solve_shallow_5_6_packed (probe56-first + FlipContextHybrid)
    // and last3_nws / last4_nws (FlipContextHybrid)
    int tested_shallow = 0;
    for (int trial = 0; trial < 20; ++trial) {
        const int target_emp = 5 + (trial % 5); // 5e..9e (20 positions)
        Board b{};
        bool found = false;
        for (int attempt = 0; attempt < 256 && !found; ++attempt) {
            Board cur = Board::initial();
            int consec_pass = 0;
            while (cur.empties() > target_emp && consec_pass < 2) {
                uint64_t mv = bb::get_moves(cur.P, cur.O);
                if (mv == 0ULL) {
                    cur = apply_pass(cur);
                    ++consec_pass;
                    continue;
                }
                consec_pass = 0;
                const int cnt = bb::popcount(mv);
                int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
                uint64_t m = mv;
                for (int k = 0; k < pick; ++k) m &= (m - 1);
                const int sq = bb::ctz(m);
                cur = apply_move(cur, sq, bb::calc_flip(cur.P, cur.O, sq));
            }
            if (cur.empties() == target_emp && bb::get_moves(cur.P, cur.O) != 0ULL) {
                b = cur;
                found = true;
            }
        }
        P2C_CHECK(found);

        const uint8_t par = compute_parity(b.P, b.O);
        uint64_t n_nott = 0, n_tt_st = 0;
        const int sc_nott = p2c::search::detail::solve_endgame_no_tt_abort(
            b.P, b.O, -64, 64, par, target_emp, n_nott, abort_guard);
        tt.clear();
        local_tt.clear();
        const int sc_tt_st = p2c::search::detail::solve_endgame_tt_abort<true>(
            b.P, b.O, -64, 64, par, target_emp, tt, 1, n_tt_st, abort_guard, 0, &local_tt);
        const int sc_tt_st2 = p2c::search::detail::solve_endgame_tt_abort<true>(
            b.P, b.O, -64, 64, par, target_emp, tt, 1, n_tt_st, abort_guard, 0, &local_tt);
        P2C_CHECK(sc_tt_st == sc_nott);
        P2C_CHECK(sc_tt_st2 == sc_nott);
        ++tested_shallow;
    }
    P2C_CHECK(tested_shallow == 20);
    std::printf("[PASS] Phase E33-A/B endgame exact integrity (%d pos 10e..16e + %d pos 5e..9e, no-TT == TT-ST == TT-MT)\n",
                tested, tested_shallow);
}

int main() {
    test_e16a_endgame_helpers();
    test_e16b_egmo3_endgame_exact();
    test_pre_e26_search_regressions();
    test_e33a_endgame_exact_integrity();
    test_mpc_eg_d2_and_csv();
    test_e13b_midgame_exact_p2core();
    test_exact_endgame_trigger();
    test_shallow_endgame_and_local_tt_1000();
    test_abort_non_pollution();
    test_4thread_fuzz_10000();
    test_smp_ffo_40_47();
    std::printf("All Layer 4 CI checks PASSED!\n");
    return 0;
}
