#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/hash.hpp"
#include "core/types.hpp"
#include "eval/eval_baseline.hpp"
#include "eval/eval_eofm.hpp"
#include "eval/eval_l2_hybrid.hpp"
#include "eval/eval_ntuple.hpp"
#include "eval/eval_p2core.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"

using namespace p2c;
using namespace p2c::eval;
using namespace p2c::search;

namespace {

struct Rng64 {
    uint64_t state;
    explicit Rng64(uint64_t seed) : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

// Connected game-tree trace operation so incremental evaluators execute real
// make_move / evaluate / unmake_move / make_pass / unmake_pass chains without resetting.
struct TraceOp {
    enum Kind : uint8_t {
        RESET = 0,
        PUSH_MOVE = 1,
        POP_MOVE = 2,
        PUSH_PASS = 3,
        POP_PASS = 4,
        LEAF_MOVE_EVAL = 5
    };
    uint64_t P;
    uint64_t O;
    uint64_t fl;
    uint8_t  sq;
    uint8_t  ply;
    Kind     kind;
    uint64_t parent_P = 0ULL;
    uint64_t parent_O = 0ULL;
};

template <typename E, bool = search::detail::has_reg_diff_v<E>>
struct BenchD1State {
    using type = int;
};
template <typename E>
struct BenchD1State<E, true> {
    using type = typename E::PreInvertedState;
};

static std::vector<std::pair<Board, int>> make_search_positions(size_t count, int target_ply, uint64_t seed) {
    std::vector<std::pair<Board, int>> out;
    out.reserve(count);
    Rng64 rng(seed);
    while (out.size() < count) {
        Board b = Board::initial();
        int ply = 0;
        int consec_pass = 0;
        while (ply < target_ply && consec_pass < 2) {
            uint64_t m = bb::get_moves(b.P, b.O);
            if (m == 0ULL) {
                b = apply_pass(b);
                ++consec_pass;
                continue;
            }
            consec_pass = 0;
            int cnt = bb::popcount(m);
            int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
            for (int k = 0; k < pick; ++k) m &= (m - 1);
            int sq = bb::ctz(m);
            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            ++ply;
        }
        if (ply == target_ply && bb::get_moves(b.P, b.O) != 0ULL) {
            out.emplace_back(b, ply);
        }
    }
    return out;
}

static void record_tree(Board b, int ply, int depth, int& eval_count, int max_evals,
                        std::vector<TraceOp>& ops) {
    if (eval_count >= max_evals) return;
    uint64_t m = bb::get_moves(b.P, b.O);
    if (m == 0ULL) {
        if (bb::get_moves(b.O, b.P) == 0ULL || depth <= 1) return;
        ops.push_back(TraceOp{b.P, b.O, 0ULL, 0, static_cast<uint8_t>(ply), TraceOp::PUSH_PASS});
        record_tree(apply_pass(b), ply, depth, eval_count, max_evals, ops);
        ops.push_back(TraceOp{b.P, b.O, 0ULL, 0, static_cast<uint8_t>(ply), TraceOp::POP_PASS});
        return;
    }

    if (depth <= 1) {
        while (m && eval_count < max_evals) {
            int sq = bb::ctz(m);
            m &= (m - 1);
            uint64_t fl = bb::calc_flip(b.P, b.O, sq);
            Board nxt = apply_move(b, sq, fl);
            ops.push_back(TraceOp{nxt.P, nxt.O, fl, static_cast<uint8_t>(sq),
                                  static_cast<uint8_t>(ply + 1), TraceOp::LEAF_MOVE_EVAL, b.P, b.O});
            ++eval_count;
        }
        return;
    }

    int branch = 0;
    while (m && branch < 5 && eval_count < max_evals) {
        int sq = bb::ctz(m);
        m &= (m - 1);
        uint64_t fl = bb::calc_flip(b.P, b.O, sq);
        ops.push_back(TraceOp{b.P, b.O, fl, static_cast<uint8_t>(sq),
                              static_cast<uint8_t>(ply), TraceOp::PUSH_MOVE});
        record_tree(apply_move(b, sq, fl), ply + 1, depth - 1, eval_count, max_evals, ops);
        ops.push_back(TraceOp{b.P, b.O, fl, static_cast<uint8_t>(sq),
                              static_cast<uint8_t>(ply), TraceOp::POP_MOVE});
        ++branch;
    }
}

static std::vector<TraceOp> make_leaf_trace(int target_evals, int& actual_evals, uint64_t seed) {
    auto roots = make_search_positions(24, 18, seed);
    std::vector<TraceOp> ops;
    ops.reserve(static_cast<size_t>(target_evals) * 2);
    actual_evals = 0;
    size_t r_idx = 0;
    while (actual_evals < target_evals) {
        const auto& [rb, rply] = roots[r_idx % roots.size()];
        ++r_idx;
        ops.push_back(TraceOp{rb.P, rb.O, 0ULL, 0, static_cast<uint8_t>(rply), TraceOp::RESET});
        const int cap = std::min(target_evals, actual_evals + 5000);
        record_tree(rb, rply, 5, actual_evals, cap, ops);
    }
    return ops;
}

template <typename Eval>
static double run_leaf_worker(const Eval& base_eval, const std::vector<TraceOp>& ops,
                              int evals_per_pass, int passes, bool with_tt_sim, int tid,
                              std::atomic<int>& ready, std::atomic<bool>& go,
                              int64_t& sink_out, bool cascade_fg_leaf = false,
                              bool d1_child_leaf = false) {
    Eval ev = base_eval;
    std::vector<uint64_t> sim_tt;
    constexpr size_t kTtMask = (64u * 1024u * 1024u / 8u) - 1u; // 64 MiB per thread
    if (with_tt_sim) {
        sim_tt.assign(kTtMask + 1u, 0ULL);
        for (size_t i = 0; i < sim_tt.size(); i += 512) {
            sim_tt[i] = static_cast<uint64_t>(i ^ tid);
        }
    }

    auto execute_trace = [&](int64_t& acc) {
        typename BenchD1State<Eval>::type d1_st{};
        bool d1_dirty = true;
        for (const auto& op : ops) {
            switch (op.kind) {
                case TraceOp::RESET:
                    if constexpr (Eval::kIncremental) ev.reset(op.P, op.O);
                    d1_dirty = true;
                    break;
                case TraceOp::PUSH_MOVE:
                    if constexpr (Eval::kIncremental) ev.make_move(op.P, op.O, op.sq, op.fl);
                    d1_dirty = true;
                    break;
                case TraceOp::POP_MOVE:
                    if constexpr (Eval::kIncremental) ev.unmake_move(op.P, op.O, op.sq, op.fl);
                    d1_dirty = true;
                    break;
                case TraceOp::PUSH_PASS:
                    if constexpr (Eval::kIncremental) ev.make_pass();
                    d1_dirty = true;
                    break;
                case TraceOp::POP_PASS:
                    if constexpr (Eval::kIncremental) ev.unmake_pass();
                    d1_dirty = true;
                    break;
                case TraceOp::LEAF_MOVE_EVAL: {
                    if (with_tt_sim) {
                        const uint64_t h = hash_board(op.P, op.O);
                        const size_t slot = static_cast<size_t>((h >> 1) & kTtMask);
                        acc += static_cast<int64_t>(sim_tt[slot] & 1ULL);
                        if ((acc & 3) == 0) {
                            sim_tt[slot] = h ^ static_cast<uint64_t>(acc);
                        }
                    }
                    if constexpr (Eval::kIncremental) {
                        if constexpr (search::detail::has_reg_diff_v<Eval>) {
                            if (d1_child_leaf) {
                                if (d1_dirty) {
                                    ev.prepare_d1_state(d1_st);
                                    d1_dirty = false;
                                }
                                const EvalOutput eo = ev.evaluate_d1_child(
                                    d1_st, op.sq, op.fl, op.P, op.O, op.ply, -32000, 32000, 0, false, ~0ULL);
                                acc += eo.score + static_cast<int64_t>(eo.sigma);
                                break;
                            }
                        }
                        ev.make_move(op.parent_P, op.parent_O, op.sq, op.fl);
                        EvalOutput eo{};
                        if constexpr (search::detail::has_cascade_fg_v<Eval>) {
                            if (cascade_fg_leaf) {
                                bool hit = false;
                                const int a = static_cast<int>(((acc * 37LL + static_cast<int64_t>(op.sq) * 131LL) & 4095LL)) - 2048;
                                eo = ev.evaluate_cascade_lazy(op.P, op.O, op.ply, ~0ULL, a, a + 1, 0, hit);
                            } else {
                                eo = ev.evaluate(op.P, op.O, op.ply);
                            }
                        } else {
                            (void)cascade_fg_leaf;
                            eo = ev.evaluate(op.P, op.O, op.ply);
                        }
                        ev.unmake_move(op.parent_P, op.parent_O, op.sq, op.fl);
                        acc += eo.score + static_cast<int64_t>(eo.sigma);
                    } else {
                        (void)cascade_fg_leaf;
                        auto eo = ev.evaluate(op.P, op.O, op.ply);
                        acc += eo.score + static_cast<int64_t>(eo.sigma);
                    }
                    break;
                }
            }
        }
    };

    // Warmup
    int64_t acc = tid;
    execute_trace(acc);

    ready.fetch_add(1, std::memory_order_release);
    while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int p = 0; p < passes; ++p) {
        execute_trace(acc);
    }
    const auto t1 = std::chrono::steady_clock::now();
    sink_out = acc;
    const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    return ns / static_cast<double>(evals_per_pass * passes);
}

struct BenchRow {
    const char* name;
    double footprint_kib;
    double lat_1t_ns;
    double lat_4t_ns;
    double lat_4t_tt_ns;
    double knps_d6_1t;
    double knps_d6_4t;
    double knps_d8_1t;
    double knps_d8_4t;
};

template <typename Eval>
static BenchRow benchmark_evaluator(const char* name, double footprint_kib, const Eval& ev,
                                    const std::vector<TraceOp>& ops, int evals_per_pass,
                                    const std::vector<std::pair<Board, int>>& pos_d6,
                                    const std::vector<std::pair<Board, int>>& pos_d8,
                                    bool fast_gate_on = false,
                                    bool d1_child_leaf = false) {
    BenchRow row{};
    row.name = name;
    row.footprint_kib = footprint_kib;

    const int kPasses = 2; // 2 * 100k = 200,000 leaf evals per worker

    // 1. 1T Solo leaf latency
    {
        std::atomic<int> ready{0};
        std::atomic<bool> go{true};
        int64_t sink = 0;
        row.lat_1t_ns = run_leaf_worker(ev, ops, evals_per_pass, kPasses, false, 0, ready, go, sink, fast_gate_on, d1_child_leaf);
        if (sink == 123456789LL) std::printf("%lld\n", static_cast<long long>(sink));
    }

    // 2. 4T Concurrent leaf latency (with/without 64 MiB/thread TT sim)
    auto run_4t_leaf = [&](bool with_tt_sim) -> double {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        double lats[4]{};
        int64_t sinks[4]{};
        std::thread ths[4];
        for (int t = 0; t < 4; ++t) {
            ths[t] = std::thread([&, t]() {
                lats[t] = run_leaf_worker(ev, ops, evals_per_pass, kPasses, with_tt_sim, t, ready, go, sinks[t], fast_gate_on, d1_child_leaf);
            });
        }
        while (ready.load(std::memory_order_acquire) < 4) {
            std::this_thread::yield();
        }
        go.store(true, std::memory_order_release);
        for (auto& th : ths) th.join();
        int64_t sum_sink = sinks[0] + sinks[1] + sinks[2] + sinks[3];
        if (sum_sink == 123456789LL) std::printf("%lld\n", static_cast<long long>(sum_sink));
        return 0.25 * (lats[0] + lats[1] + lats[2] + lats[3]);
    };

    row.lat_4t_ns    = run_4t_leaf(false);
    row.lat_4t_tt_ns = run_4t_leaf(true);

    // 3. Real SearchEngine<Eval> NPS (1T vs 4T independent self-play)
    MpcTable bench_mpc;
    if (fast_gate_on) {
        (void)bench_mpc.load_csv("data/mpc_default.csv");
    }
    auto measure_search_1t = [&](int depth, const std::vector<std::pair<Board, int>>& positions) -> double {
        TranspositionTable tt(64);
        SearchEngine<Eval> engine(tt, fast_gate_on ? &bench_mpc : nullptr, ev);
        SearchConfig cfg{};
        cfg.max_depth = depth;
        cfg.endgame_exact_empties = 0;
        cfg.num_threads = 1;
        cfg.mpc_enabled = fast_gate_on;
        cfg.mpc_level   = fast_gate_on ? 1 : 0;
        cfg.fast_gate   = fast_gate_on;

        (void)engine.search(positions[0].first.P, positions[0].first.O, positions[0].second, cfg);
        tt.clear();

        uint64_t total_nodes = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (const auto& [b, ply] : positions) {
            auto r = engine.search(b.P, b.O, ply, cfg);
            total_nodes += r.nodes;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        return static_cast<double>(total_nodes) / (sec * 1000.0);
    };

    auto measure_search_4t_indep = [&](int depth, const std::vector<std::pair<Board, int>>& positions) -> double {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        uint64_t t_nodes[4]{};
        std::thread ths[4];

        for (int t = 0; t < 4; ++t) {
            ths[t] = std::thread([&, t]() {
                TranspositionTable tt(64);
                SearchEngine<Eval> engine(tt, fast_gate_on ? &bench_mpc : nullptr, ev);
                SearchConfig cfg{};
                cfg.max_depth = depth;
                cfg.endgame_exact_empties = 0;
                cfg.num_threads = 1;
                cfg.mpc_enabled = fast_gate_on;
                cfg.mpc_level   = fast_gate_on ? 1 : 0;
                cfg.fast_gate   = fast_gate_on;

                (void)engine.search(positions[0].first.P, positions[0].first.O, positions[0].second, cfg);
                tt.clear();

                ready.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }

                uint64_t nsum = 0;
                for (size_t i = 0; i < positions.size(); ++i) {
                    const auto& [b, ply] = positions[(i + static_cast<size_t>(t)) % positions.size()];
                    auto r = engine.search(b.P, b.O, ply, cfg);
                    nsum += r.nodes;
                }
                t_nodes[t] = nsum;
            });
        }

        while (ready.load(std::memory_order_acquire) < 4) {
            std::this_thread::yield();
        }
        const auto t0 = std::chrono::steady_clock::now();
        go.store(true, std::memory_order_release);
        for (auto& th : ths) th.join();
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const uint64_t sum = t_nodes[0] + t_nodes[1] + t_nodes[2] + t_nodes[3];
        return static_cast<double>(sum) / (sec * 1000.0);
    };

    row.knps_d6_1t = measure_search_1t(6, pos_d6);
    row.knps_d6_4t = measure_search_4t_indep(6, pos_d6);
    row.knps_d8_1t = measure_search_1t(8, pos_d8);
    row.knps_d8_4t = measure_search_4t_indep(8, pos_d8);

    std::printf("  Done: %-18s | Leaf 1T=%5.1f ns, 4T=%5.1f ns, 4T+TT=%5.1f ns | d6 1T=%6.1f / 4T=%7.1f kNPS | d8 1T=%6.1f / 4T=%7.1f kNPS\n",
                row.name, row.lat_1t_ns, row.lat_4t_ns, row.lat_4t_tt_ns,
                row.knps_d6_1t, row.knps_d6_4t, row.knps_d8_1t, row.knps_d8_4t);
    std::fflush(stdout);
    return row;
}

} // namespace

int main(int argc, char** argv) {
    std::string eofm_weights_path;
    std::string eofm_fg_path;
    std::string p2core_weights_path;
    std::string p2core_v2_weights_path;
    std::string p2core_v3_weights_path;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--eofm-weights") == 0)      eofm_weights_path      = argv[i + 1];
        if (std::strcmp(argv[i], "--eofm-fg") == 0)           eofm_fg_path           = argv[i + 1];
        if (std::strcmp(argv[i], "--p2core-weights") == 0)    p2core_weights_path    = argv[i + 1];
        if (std::strcmp(argv[i], "--p2core-v2-weights") == 0) p2core_v2_weights_path = argv[i + 1];
        if (std::strcmp(argv[i], "--p2core-v3-weights") == 0) p2core_v3_weights_path = argv[i + 1];
    }

    std::printf("Preparing Neoverse N1 Eval Microbenchmark...\n");
    int actual_evals = 0;
    const auto leaf_ops = make_leaf_trace(100000, actual_evals, 0xBE11C0DEULL);
    const auto pos_d6   = make_search_positions(8, 22, 0xD62026ULL);
    const auto pos_d8   = make_search_positions(4, 24, 0xD82026ULL);

    auto w_a = std::make_shared<FusedNTupleEval::Weights>();
    w_a->randomize(0xA1A2A3A4ULL, false);

    auto w_b8 = std::make_shared<L2HybridEval<8>::Weights>();
    w_b8->randomize(0xB8B8B8B8ULL, false);

    auto w_b16 = std::make_shared<L2HybridEval<16>::Weights>();
    w_b16->randomize(0xB16B16B1ULL, false);

    auto w_eofm = std::make_shared<EoFmEval::Weights>();
    if (!eofm_weights_path.empty()) {
        if (!w_eofm->load_p2z(eofm_weights_path)) {
            std::fprintf(stderr, "Failed to load --eofm-weights '%s'\n", eofm_weights_path.c_str());
            return 1;
        }
    } else {
        w_eofm->randomize(0xE0F50050ULL, false);
        for (int st = 0; st < EoFmEval::kNumStages; ++st) {
            auto& tab = w_eofm->stages[static_cast<size_t>(st)];
            for (int i = 0; i < EoFmEval::kS1States; ++i) {
                tab.s1[i].var = static_cast<uint16_t>(tab.s1[i].var % 64u);
            }
        }
        w_eofm->symmetrize();
    }

    MobilityEval mob_eval;
    FusedNTupleEval raw64_eval(w_a, false);
    FusedNTupleEval cand_a_eval(w_a, true);
    L2HybridEval<8> cand_b8_eval(w_b8);
    L2HybridEval<16> cand_b16_eval(w_b16);
    EoFmEval eofm_eval(w_eofm);
    if (!eofm_fg_path.empty() && !eofm_eval.load_fast_gate_csv(eofm_fg_path)) {
        std::fprintf(stderr, "Failed to load --eofm-fg '%s'\n", eofm_fg_path.c_str());
        return 1;
    }

    auto w_p2core = std::make_shared<P2CoreEval::Weights>();
    if (!p2core_weights_path.empty()) {
        if (!w_p2core->load(p2core_weights_path)) {
            std::fprintf(stderr, "Failed to load --p2core-weights '%s'\n", p2core_weights_path.c_str());
            return 1;
        }
    } else {
        Rng64 p2rng(0xC02E0001ULL);
        for (int st = 0; st < P2CoreEval::kNumStages; ++st) {
            auto& tab = w_p2core->stages[static_cast<size_t>(st)];
            for (int i = 0; i < P2CoreEval::kTotalStates; ++i) {
                tab.w[i] = static_cast<int16_t>(static_cast<int64_t>(p2rng.next() % 1025ULL) - 512);
            }
            tab.nl_enabled = 1u;
            for (int j = 0; j < P2CoreEval::kNlHidden; ++j) {
                tab.nl_w2[j] = static_cast<int16_t>((j & 1) ? 64 : -64);
                for (int k = 0; k < P2CoreEval::kNumGroups; ++k) {
                    tab.nl_w1[j][k] = static_cast<int16_t>(static_cast<int64_t>(p2rng.next() % 129ULL) - 64);
                }
            }
        }
        w_p2core->symmetrize();
    }
    P2CoreEval p2core_lin_eval(w_p2core, false, false);
    P2CoreEval p2core_full_eval(w_p2core, true, true);
    auto w_p2core60 = std::make_shared<P2CoreEval::Weights>(P2CoreEval::kMaxStages);
    {
        Rng64 p2rng60(0xC02E0060ULL);
        for (int st = 0; st < P2CoreEval::kMaxStages; ++st) {
            auto& tab = w_p2core60->stages[static_cast<size_t>(st)];
            for (int i = 0; i < P2CoreEval::kTotalStates; ++i) {
                tab.w[i] = static_cast<int16_t>(static_cast<int64_t>(p2rng60.next() % 1025ULL) - 512);
            }
        }
        w_p2core60->symmetrize();
    }
    P2CoreEval p2core60_lin_eval(w_p2core60, false, false);

    auto w_p2core_v2_60 = std::make_shared<P2CoreV2Eval::Weights>(P2CoreV2Eval::kMaxStages);
    if (!p2core_v2_weights_path.empty()) {
        if (!w_p2core_v2_60->load(p2core_v2_weights_path)) {
            std::fprintf(stderr, "Failed to load --p2core-v2-weights '%s'\n", p2core_v2_weights_path.c_str());
            return 1;
        }
    } else {
        Rng64 p2rng_v2(0xC02E0260ULL);
        for (int st = 0; st < P2CoreV2Eval::kMaxStages; ++st) {
            auto& tab = w_p2core_v2_60->stages[static_cast<size_t>(st)];
            for (int i = 0; i < P2CoreV2Eval::kTotalStates; ++i) {
                tab.w[i] = static_cast<int16_t>(static_cast<int64_t>(p2rng_v2.next() % 1025ULL) - 512);
            }
            for (int i = 0; i < P2CoreV2Eval::kSurplusStates; ++i) {
                tab.surplus[i] = static_cast<int16_t>(static_cast<int64_t>(p2rng_v2.next() % 513ULL) - 256);
            }
        }
        w_p2core_v2_60->symmetrize();
    }
    P2CoreV2Eval p2core_v2_60_lin_eval(w_p2core_v2_60, false, false);

    auto w_p2core_v3_60 = std::make_shared<P2CoreV3Eval::Weights>(P2CoreV3Eval::kMaxStages);
    if (!p2core_v3_weights_path.empty()) {
        if (!w_p2core_v3_60->load(p2core_v3_weights_path)) {
            std::fprintf(stderr, "Failed to load --p2core-v3-weights '%s'\n", p2core_v3_weights_path.c_str());
            return 1;
        }
    } else {
        Rng64 p2rng_v3(0xC02E0360ULL);
        for (int st = 0; st < P2CoreV3Eval::kMaxStages; ++st) {
            auto& tab = w_p2core_v3_60->stages[static_cast<size_t>(st)];
            for (int i = 0; i < P2CoreV3Eval::kV3NumI8States; ++i) {
                tab.w_i8[i] = static_cast<int8_t>(static_cast<int64_t>(p2rng_v3.next() % 65ULL) - 32);
            }
            for (int i = 0; i < P2CoreV3Eval::kV3NumI16States; ++i) {
                tab.w_i16[i] = static_cast<int16_t>(static_cast<int64_t>(p2rng_v3.next() % 1025ULL) - 512);
            }
            for (int i = 0; i < P2CoreV3Eval::kSurplusStates; ++i) {
                tab.surplus[i] = static_cast<int16_t>(static_cast<int64_t>(p2rng_v3.next() % 513ULL) - 256);
            }
            for (int i = 0; i < P2CoreV3Eval::kParityStates; ++i) {
                tab.parity_lut[i] = static_cast<int16_t>(static_cast<int64_t>(p2rng_v3.next() % 257ULL) - 128);
            }
            for (int i = 0; i < P2CoreV3Eval::kPotMobStates; ++i) {
                tab.potmob_diff[i] = static_cast<int16_t>(static_cast<int64_t>(p2rng_v3.next() % 257ULL) - 128);
            }
            for (int i = 0; i < P2CoreV3Eval::kEdgeStabStates; ++i) {
                tab.edge_stab_diff[i] = static_cast<int16_t>(static_cast<int64_t>(p2rng_v3.next() % 257ULL) - 128);
            }
            tab.qb_enabled = 1u;
            for (int i = 0; i < P2CoreV3Eval::kQuadBilinearDim; ++i) {
                const int q = static_cast<int>(p2rng_v3.next() % 81ULL) - 40;
                tab.qb_w[i] = static_cast<float>(q) * 0.001f;
            }
        }
        w_p2core_v3_60->symmetrize();
    }
    P2CoreV3Eval p2core_v3_60_lin_eval(w_p2core_v3_60, false, false);
    P2CoreV3Eval p2core_v3_60_full_eval(w_p2core_v3_60, true, false);

    // Measure empirical Gate-1 / Gate-2 / Stage-3 breakdown across the leaf trace for EO-FM 50 (FG ON)
    {
        EoFmEval probe = eofm_eval;
        int64_t acc = 0;
        uint64_t g1 = 0, g2 = 0, s3 = 0;
        for (const auto& op : leaf_ops) {
            switch (op.kind) {
                case TraceOp::RESET:      probe.reset(op.P, op.O); break;
                case TraceOp::PUSH_MOVE:  probe.make_move(op.P, op.O, op.sq, op.fl); break;
                case TraceOp::POP_MOVE:   probe.unmake_move(op.P, op.O, op.sq, op.fl); break;
                case TraceOp::PUSH_PASS:  probe.make_pass(); break;
                case TraceOp::POP_PASS:   probe.unmake_pass(); break;
                case TraceOp::LEAF_MOVE_EVAL: {
                    probe.make_move(op.parent_P, op.parent_O, op.sq, op.fl);
                    bool hit = false;
                    uint8_t stg = 0;
                    const int a = static_cast<int>(((acc * 37LL + static_cast<int64_t>(op.sq) * 131LL) & 4095LL)) - 2048;
                    const auto eo = probe.evaluate_cascade_lazy(op.P, op.O, op.ply, ~0ULL, a, a + 1, 0, hit, &stg);
                    probe.unmake_move(op.parent_P, op.parent_O, op.sq, op.fl);
                    acc += eo.score + static_cast<int64_t>(eo.sigma);
                    if (stg == 1u) ++g1;
                    else if (stg == 2u) ++g2;
                    else ++s3;
                    break;
                }
            }
        }
        const double tot = static_cast<double>(std::max<uint64_t>(1, g1 + g2 + s3));
        std::printf("EO-FM FG Trace Skip Breakdown (n=%llu): G1=%.1f%% G2=%.1f%% TotalSkip=%.1f%% S3_Full=%.1f%%\n",
                    static_cast<unsigned long long>(g1 + g2 + s3),
                    100.0 * static_cast<double>(g1) / tot,
                    100.0 * static_cast<double>(g2) / tot,
                    100.0 * static_cast<double>(g1 + g2) / tot,
                    100.0 * static_cast<double>(s3) / tot);
    }

    const double ca_kib   = static_cast<double>(w_a->memory_bytes()) / 1024.0;
    const double cb8_kib  = static_cast<double>(L2HybridEval<8>::Weights::memory_bytes()) / 1024.0;
    const double cb16_kib = static_cast<double>(L2HybridEval<16>::Weights::memory_bytes()) / 1024.0;
    const double eofm_kib   = static_cast<double>(w_eofm->memory_bytes()) / 1024.0;
    const double p2core_kib   = static_cast<double>(w_p2core->memory_bytes()) / 1024.0;
    const double p2core60_kib    = static_cast<double>(w_p2core60->memory_bytes()) / 1024.0;
    const double p2core_v2_60_kib = static_cast<double>(w_p2core_v2_60->memory_bytes()) / 1024.0;
    const double p2core_v3_60_kib = static_cast<double>(w_p2core_v3_60->memory_bytes()) / 1024.0;

    std::vector<BenchRow> rows;
    rows.push_back(benchmark_evaluator("MobilityEval",     0.0,          mob_eval,          leaf_ops, actual_evals, pos_d6, pos_d8));
    rows.push_back(benchmark_evaluator("RAW_NTUPLE_64",    ca_kib,       raw64_eval,        leaf_ops, actual_evals, pos_d6, pos_d8));
    rows.push_back(benchmark_evaluator("Cand A Full SDOT", ca_kib,       cand_a_eval,       leaf_ops, actual_evals, pos_d6, pos_d8));
    rows.push_back(benchmark_evaluator("Cand B (32->8)",   cb8_kib,      cand_b8_eval,      leaf_ops, actual_evals, pos_d6, pos_d8));
    rows.push_back(benchmark_evaluator("Cand B (32->16)",  cb16_kib,     cand_b16_eval,     leaf_ops, actual_evals, pos_d6, pos_d8));
    rows.push_back(benchmark_evaluator("EO-FM 50 (Full)",  eofm_kib,     eofm_eval,         leaf_ops, actual_evals, pos_d6, pos_d8, false));
    rows.push_back(benchmark_evaluator("EO-FM 50 (FG ON)", eofm_kib,     eofm_eval,         leaf_ops, actual_evals, pos_d6, pos_d8, true));
    rows.push_back(benchmark_evaluator("P2Core-Lin",       p2core_kib,   p2core_lin_eval,   leaf_ops, actual_evals, pos_d6, pos_d8, false));
    rows.push_back(benchmark_evaluator("P2Core-Lin (60st)",p2core60_kib, p2core60_lin_eval, leaf_ops, actual_evals, pos_d6, pos_d8, false));
    rows.push_back(benchmark_evaluator("P2Core-Lin (d1)",  p2core_kib,   p2core_lin_eval,   leaf_ops, actual_evals, pos_d6, pos_d8, false, true));
    rows.push_back(benchmark_evaluator("P2Core-Full",      p2core_kib,       p2core_full_eval,      leaf_ops, actual_evals, pos_d6, pos_d8, false));
    rows.push_back(benchmark_evaluator("P2CoreV2-Lin (60st)", p2core_v2_60_kib, p2core_v2_60_lin_eval, leaf_ops, actual_evals, pos_d6, pos_d8, false));
    rows.push_back(benchmark_evaluator("P2CoreV3-Lin (60st)", p2core_v3_60_kib, p2core_v3_60_lin_eval, leaf_ops, actual_evals, pos_d6, pos_d8, false, false));
    rows.push_back(benchmark_evaluator("P2CoreV3-Lin (d1)",   p2core_v3_60_kib, p2core_v3_60_lin_eval, leaf_ops, actual_evals, pos_d6, pos_d8, false, true));
    rows.push_back(benchmark_evaluator("P2CoreV3-Full (60st)",p2core_v3_60_kib, p2core_v3_60_full_eval,leaf_ops, actual_evals, pos_d6, pos_d8, false, false));

    std::printf("\n=========================================================================================================\n");
    std::printf("Model                   Size(KiB) | Leaf1T(ns)  Leaf4T(ns)  4T+TT(ns) (Deg) |  d6 1T/4T (kNPS)  |  d8 1T/4T (kNPS)\n");
    std::printf("---------------------------------------------------------------------------------------------------------\n");
    for (const auto& r : rows) {
        const double deg = r.lat_4t_tt_ns / r.lat_1t_ns;
        std::printf("%-22s %9.1f | %10.1f  %10.1f  %9.1f (%4.2fx) | %7.1f / %7.1f | %7.1f / %7.1f\n",
                    r.name, r.footprint_kib, r.lat_1t_ns, r.lat_4t_ns, r.lat_4t_tt_ns, deg,
                    r.knps_d6_1t, r.knps_d6_4t, r.knps_d8_1t, r.knps_d8_4t);
    }
    std::printf("=========================================================================================================\n");
    return 0;
}
