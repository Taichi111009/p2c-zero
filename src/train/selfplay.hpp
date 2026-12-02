#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/hash.hpp"
#include "core/types.hpp"
#include "search/endgame.hpp"
#include "search/mpc.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"
#include "train/ring_buffer.hpp"

namespace p2c::train {

struct SelfPlayConfig {
    int      num_threads              = 4;
    int      num_games                = 200;
    size_t   tt_mb_per_thread         = 64;
    bool     gen0_bootstrap           = false;
    int      endgame_empties          = 12;
    int      search_depth             = 4;
    bool     mpc_enabled              = false;
    bool     mpc_dyn_t                = true;
    float    mpc_t_base               = 1.55f;
    int      opening_random_plies     = 8;    // Backward-compat fixed random opening length
    int      opening_random_min_plies = 8;    // Variable random opening minimum plies
    int      opening_random_max_plies = 8;    // Variable random opening maximum plies
    int      midgame_tie_margin       = 64;   // 64 = 0.5 disc allowed tie-break window for ply >= open_plies
    float    epsilon_greedy_prob      = 0.0f; // Experimental off-policy exploration (marks prior turns FLAG_OFFPOLICY_TRUNCATE)
    bool     treestrap_enabled        = false;
    int      treestrap_min_depth      = 4;
    int      treestrap_max_per_game   = 50;
    uint16_t gen_id                   = 0;
    uint64_t seed                     = 0x5E1F91A7ULL;
};

struct SelfPlayStats {
    uint64_t games_completed   = 0;
    uint64_t samples_written   = 0;
    uint64_t total_nodes       = 0;
    uint64_t pass_samples      = 0;
    uint64_t offpolicy_samples = 0;
    uint64_t exact_samples     = 0;
    uint64_t treestrap_samples = 0;
    double   elapsed_sec       = 0.0;

    double games_per_sec() const noexcept {
        return (elapsed_sec > 0.0) ? (static_cast<double>(games_completed) / elapsed_sec) : 0.0;
    }
    double samples_per_sec() const noexcept {
        return (elapsed_sec > 0.0) ? (static_cast<double>(samples_written) / elapsed_sec) : 0.0;
    }
};

namespace detail {

struct Rng64 {
    uint64_t state;
    explicit Rng64(uint64_t seed) : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double next_unit() noexcept {
        return static_cast<double>(next() >> 11) * (1.0 / static_cast<double>(1ULL << 53));
    }
};

inline int pick_random_legal_sq(uint64_t moves, Rng64& rng) noexcept {
    const int cnt = bb::popcount(moves);
    const int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
    uint64_t m = moves;
    for (int k = 0; k < pick; ++k) m &= (m - 1);
    return bb::ctz(m);
}

inline void backfill_final_diff(std::vector<TrainingSample>& samples,
                                  const std::vector<bool>& sample_stm_is_black,
                                  const Board& terminal_board,
                                  bool terminal_stm_is_black) noexcept {
    const int black_diff = terminal_stm_is_black
                               ? final_disc_diff(terminal_board.P, terminal_board.O)
                               : final_disc_diff(terminal_board.O, terminal_board.P);
    for (size_t i = 0; i < samples.size(); ++i) {
        const int diff = sample_stm_is_black[i] ? black_diff : -black_diff;
        samples[i].final_diff = static_cast<int8_t>(diff);
    }
}

template <typename Eval>
inline void accumulate_stats(const std::vector<TrainingSample>& samples, SelfPlayStats& st) noexcept {
    st.samples_written += samples.size();
    for (const auto& s : samples) {
        if (s.flags & FLAG_AFTER_PASS)        ++st.pass_samples;
        if (s.flags & FLAG_OFFPOLICY_TRUNCATE) ++st.offpolicy_samples;
        if (s.flags & FLAG_ENDGAME_EXACT)     ++st.exact_samples;
    }
    (void)sizeof(Eval);
}

inline void play_gen0_game(search::TranspositionTable& tt, uint8_t& tt_gen,
                           const SelfPlayConfig& cfg, Rng64& rng,
                           std::vector<TrainingSample>& samples,
                           SelfPlayStats& worker_stats) {
    samples.clear();
    samples.reserve(64);
    std::vector<bool> sample_stm_is_black;
    sample_stm_is_black.reserve(64);

    Board b = Board::initial();
    int ply = 0;
    bool stm_is_black = true;
    bool after_pass = false;
    int consec_pass = 0;

    // 1. Uniform random play down to cfg.endgame_empties
    while (consec_pass < 2) {
        const int empties = b.empties();
        if (empties <= cfg.endgame_empties || empties == 0) break;

        const uint64_t moves = bb::get_moves(b.P, b.O);
        if (moves == 0ULL) {
            if (bb::get_moves(b.O, b.P) == 0ULL) {
                consec_pass = 2;
                break;
            }
            // Do NOT record forced-pass states; mark next playable turn FLAG_AFTER_PASS
            b = apply_pass(b);
            stm_is_black = !stm_is_black;
            after_pass = true;
            ++consec_pass;
            continue;
        }
        consec_pass = 0;

        TrainingSample s{};
        s.P            = b.P;
        s.O            = b.O;
        s.search_score = 0;
        s.final_diff   = 0;
        s.ply          = static_cast<uint8_t>(ply);
        s.flags        = after_pass ? FLAG_AFTER_PASS : 0u;
        s.search_depth = 0u;
        s.gen_id       = cfg.gen_id;
        samples.push_back(s);
        sample_stm_is_black.push_back(stm_is_black);
        after_pass = false;

        const int sq = pick_random_legal_sq(moves, rng);
        const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
        b = apply_move(b, sq, fl);
        stm_is_black = !stm_is_black;
        ++ply;
    }

    // 2. Exact endgame oracle solve & playout for remaining empties
    while (consec_pass < 2) {
        const int empties = b.empties();
        if (empties == 0) break;

        const uint64_t moves = bb::get_moves(b.P, b.O);
        if (moves == 0ULL) {
            if (bb::get_moves(b.O, b.P) == 0ULL) {
                consec_pass = 2;
                break;
            }
            b = apply_pass(b);
            stm_is_black = !stm_is_black;
            after_pass = true;
            ++consec_pass;
            continue;
        }
        consec_pass = 0;

        int best_sq = MOVE_NONE;
        uint64_t nodes = 0;
        tt_gen = static_cast<uint8_t>((tt_gen + 1) & 0x7F);
        const int eg_diff = search::solve_endgame_nws(b.P, b.O, tt, tt_gen, best_sq, nodes, 0);
        worker_stats.total_nodes += nodes;
        if (best_sq < 0 || best_sq >= 64 || !((moves >> best_sq) & 1ULL)) {
            best_sq = bb::ctz(moves);
        }

        TrainingSample s{};
        s.P            = b.P;
        s.O            = b.O;
        s.search_score = static_cast<int16_t>(std::clamp(eg_diff * SCORE_UNIT, -SCORE_MAX, SCORE_MAX));
        s.final_diff   = 0;
        s.ply          = static_cast<uint8_t>(ply);
        s.flags        = static_cast<uint8_t>(FLAG_ENDGAME_EXACT | (after_pass ? FLAG_AFTER_PASS : 0u));
        s.search_depth = static_cast<uint8_t>(std::min(empties, 63));
        s.gen_id       = cfg.gen_id;
        samples.push_back(s);
        sample_stm_is_black.push_back(stm_is_black);
        after_pass = false;

        const uint64_t fl = bb::calc_flip(b.P, b.O, best_sq);
        b = apply_move(b, best_sq, fl);
        stm_is_black = !stm_is_black;
        ++ply;
    }

    backfill_final_diff(samples, sample_stm_is_black, b, stm_is_black);
    MmapRingBuffer::finalize_game_flags(samples, -1);
}

struct GameTreeStrapSink {
    static constexpr size_t kDedupSlots = 4096u;
    std::array<uint64_t, kDedupSlots> keys{};
    std::array<uint32_t, kDedupSlots> stamps{};
    uint32_t epoch = 1u;
    uint64_t seen  = 0ULL;

    void reset_game() noexcept {
        seen = 0ULL;
        if (++epoch == 0u) {
            stamps.fill(0u);
            epoch = 1u;
        }
    }

    void absorb_move(const search::TreeStrapCollector& col, size_t max_per_game, uint16_t gen_id,
                     Rng64& rng, std::vector<TrainingSample>& out) {
        if (max_per_game == 0) return;
        for (const auto& node : col.samples) {
            const uint64_t key = p2c::hash_board(node.P, node.O);
            const size_t slot  = static_cast<size_t>(key) & (kDedupSlots - 1u);
            if (stamps[slot] == epoch && keys[slot] == key) continue;
            stamps[slot] = epoch;
            keys[slot]   = key;

            TrainingSample ts{};
            ts.P            = node.P;
            ts.O            = node.O;
            ts.search_score = node.search_score;
            ts.final_diff   = 0;
            ts.ply          = node.ply;
            ts.flags        = static_cast<uint8_t>(node.flags | FLAG_GAME_END);
            ts.search_depth = node.search_depth;
            ts.gen_id       = gen_id;

            ++seen;
            if (out.size() < max_per_game) {
                out.push_back(ts);
            } else {
                size_t min_idx = 0;
                for (size_t i = 1; i < out.size(); ++i) {
                    if (out[i].search_depth < out[min_idx].search_depth) {
                        min_idx = i;
                    }
                }
                if (ts.search_depth > out[min_idx].search_depth) {
                    out[min_idx] = ts;
                } else {
                    const uint64_t j = rng.next() % seen;
                    if (j < max_per_game && out[static_cast<size_t>(j)].search_depth <= ts.search_depth) {
                        out[static_cast<size_t>(j)] = ts;
                    }
                }
            }
        }
    }
};

template <typename Eval>
inline int play_search_game(search::SearchEngine<Eval>& engine,
                            search::TranspositionTable& tt,
                            uint8_t& tt_gen,
                            const SelfPlayConfig& cfg,
                            Rng64& rng,
                            std::vector<TrainingSample>& samples,
                            int& out_last_offpolicy_idx,
                            SelfPlayStats& worker_stats,
                            search::TreeStrapCollector* ts_collector = nullptr,
                            GameTreeStrapSink* ts_sink = nullptr,
                            std::vector<TrainingSample>* ts_samples = nullptr) {
    samples.clear();
    samples.reserve(64);
    if (ts_samples != nullptr) ts_samples->clear();
    if (ts_sink != nullptr) ts_sink->reset_game();
    std::vector<bool> sample_stm_is_black;
    sample_stm_is_black.reserve(64);
    out_last_offpolicy_idx = -1;

    int open_min = cfg.opening_random_min_plies;
    int open_max = cfg.opening_random_max_plies;
    if (open_min == 8 && open_max == 8 && cfg.opening_random_plies != 8) {
        open_min = cfg.opening_random_plies;
        open_max = cfg.opening_random_plies;
    }
    open_min = std::max(0, open_min);
    open_max = std::max(open_min, open_max);
    const int open_plies = (open_max > open_min)
        ? (open_min + static_cast<int>(rng.next() % static_cast<uint64_t>(open_max - open_min + 1)))
        : open_min;
    const size_t ts_cap = static_cast<size_t>(std::max(0, cfg.treestrap_max_per_game));

    Board b = Board::initial();
    int ply = 0;
    bool stm_is_black = true;
    bool after_pass = false;
    int consec_pass = 0;

    search::SearchConfig scfg{};
    scfg.max_depth             = cfg.search_depth;
    scfg.endgame_exact_empties = cfg.endgame_empties;
    scfg.time_limit_ms         = 0;
    scfg.num_threads           = 1;
    scfg.mpc_enabled           = cfg.mpc_enabled;
    scfg.mpc_dyn_t             = cfg.mpc_dyn_t;
    scfg.mpc_t_base            = cfg.mpc_t_base;
    scfg.mpc_level             = cfg.mpc_enabled ? 1u : 0u;

    while (consec_pass < 2) {
        const int empties = b.empties();
        if (empties == 0) break;

        const uint64_t moves = bb::get_moves(b.P, b.O);
        if (moves == 0ULL) {
            if (bb::get_moves(b.O, b.P) == 0ULL) {
                consec_pass = 2;
                break;
            }
            // Do NOT record forced-pass states; mark next playable turn FLAG_AFTER_PASS
            b = apply_pass(b);
            stm_is_black = !stm_is_black;
            after_pass = true;
            ++consec_pass;
            continue;
        }
        consec_pass = 0;

        // Opening diversity strictly confined to ply < open_plies
        if (ply < open_plies && empties > cfg.endgame_empties) {
            const int sq = pick_random_legal_sq(moves, rng);
            const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
            b = apply_move(b, sq, fl);
            stm_is_black = !stm_is_black;
            after_pass = false;
            ++ply;
            continue;
        }

        if (empties <= cfg.endgame_empties) {
            int best_sq = MOVE_NONE;
            uint64_t nodes = 0;
            tt_gen = static_cast<uint8_t>((tt_gen + 1) & 0x7F);
            const int eg_diff = search::solve_endgame_nws(b.P, b.O, tt, tt_gen, best_sq, nodes, 0);
            worker_stats.total_nodes += nodes;
            if (best_sq < 0 || best_sq >= 64 || !((moves >> best_sq) & 1ULL)) {
                best_sq = bb::ctz(moves);
            }

            TrainingSample s{};
            s.P            = b.P;
            s.O            = b.O;
            s.search_score = static_cast<int16_t>(std::clamp(eg_diff * SCORE_UNIT, -SCORE_MAX, SCORE_MAX));
            s.final_diff   = 0;
            s.ply          = static_cast<uint8_t>(ply);
            s.flags        = static_cast<uint8_t>(FLAG_ENDGAME_EXACT | (after_pass ? FLAG_AFTER_PASS : 0u));
            s.search_depth = static_cast<uint8_t>(std::min(empties, 63));
            s.gen_id       = cfg.gen_id;
            samples.push_back(s);
            sample_stm_is_black.push_back(stm_is_black);
            after_pass = false;

            const uint64_t fl = bb::calc_flip(b.P, b.O, best_sq);
            b = apply_move(b, best_sq, fl);
            stm_is_black = !stm_is_black;
            ++ply;
            continue;
        }

        const auto res = engine.search(b.P, b.O, ply, scfg, ts_collector);
        worker_stats.total_nodes += res.nodes;
        if (ts_collector != nullptr && ts_sink != nullptr && ts_samples != nullptr && !ts_collector->samples.empty()) {
            ts_sink->absorb_move(*ts_collector, ts_cap, cfg.gen_id, rng, *ts_samples);
        }

        TrainingSample s{};
        s.P            = b.P;
        s.O            = b.O;
        s.search_score = static_cast<int16_t>(std::clamp(res.score, -SCORE_MAX, SCORE_MAX));
        s.final_diff   = 0;
        s.ply          = static_cast<uint8_t>(ply);
        s.flags        = static_cast<uint8_t>((res.exact_endgame ? FLAG_ENDGAME_EXACT : 0u) |
                                              (after_pass ? FLAG_AFTER_PASS : 0u));
        s.search_depth = static_cast<uint8_t>(std::min(res.completed_depth, 63));
        s.gen_id       = cfg.gen_id;
        samples.push_back(s);
        sample_stm_is_black.push_back(stm_is_black);
        after_pass = false;

        int chosen_sq = res.best_move;
        if (chosen_sq < 0 || chosen_sq >= 64 || !((moves >> chosen_sq) & 1ULL)) {
            chosen_sq = bb::ctz(moves);
        }

        // Midgame move selection: either experimental epsilon-greedy blunder (flags prior turns!)
        // or bounded tie-break among moves within midgame_tie_margin (0.5 disc).
        const int num_moves = bb::popcount(moves);
        if (num_moves > 1 && cfg.epsilon_greedy_prob > 0.0f && !res.exact_endgame &&
            rng.next_unit() < static_cast<double>(cfg.epsilon_greedy_prob)) {
            const int alt = pick_random_legal_sq(moves, rng);
            if (alt != chosen_sq) {
                chosen_sq = alt;
                out_last_offpolicy_idx = static_cast<int>(samples.size()) - 1;
            }
        } else if (num_moves > 1 && cfg.midgame_tie_margin > 0 && !res.exact_endgame) {
            int candidates[32];
            int ncand = 0;
            candidates[ncand++] = chosen_sq;

            const int threshold = res.score - cfg.midgame_tie_margin;
            uint64_t rem = moves & ~(1ULL << chosen_sq);
            while (rem) {
                const int sq = bb::ctz(rem);
                rem &= (rem - 1);
                if (engine.prove_move_ge(b.P, b.O, sq, scfg.max_depth, ply, threshold,
                                         scfg, worker_stats.total_nodes)) {
                    candidates[ncand++] = sq;
                }
            }
            if (ncand > 1) {
                chosen_sq = candidates[static_cast<int>(rng.next() % static_cast<uint64_t>(ncand))];
            }
        }

        const uint64_t fl = bb::calc_flip(b.P, b.O, chosen_sq);
        b = apply_move(b, chosen_sq, fl);
        stm_is_black = !stm_is_black;
        ++ply;
    }

    backfill_final_diff(samples, sample_stm_is_black, b, stm_is_black);
    MmapRingBuffer::finalize_game_flags(samples, out_last_offpolicy_idx);
    return static_cast<int>(samples.size());
}

} // namespace detail

// Run independent self-play games across cfg.num_threads threads (each thread owns
// an isolated TT and SearchEngine<Eval>, eliminating lock contention).
template <typename Eval>
inline SelfPlayStats run_selfplay(const Eval& base_eval, const search::MpcTable* mpc,
                                  MmapRingBuffer& ring_buf, const SelfPlayConfig& cfg) {
    const int nthreads = std::max(1, cfg.num_threads);
    const int total_games = std::max(0, cfg.num_games);
    std::atomic<int> next_game{0};
    std::vector<SelfPlayStats> t_stats(static_cast<size_t>(nthreads));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nthreads));

    const auto t0 = std::chrono::steady_clock::now();
    for (int tid = 0; tid < nthreads; ++tid) {
        workers.emplace_back([&, tid]() {
            search::TranspositionTable tt(cfg.tt_mb_per_thread);
            search::SearchEngine<Eval> engine(tt, mpc, base_eval);
            uint8_t tt_gen = 1u;
            detail::Rng64 rng(cfg.seed ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(tid + 1)));
            std::vector<TrainingSample> samples;
            std::vector<TrainingSample> ts_samples;
            std::unique_ptr<search::TreeStrapCollector> ts_col;
            std::unique_ptr<detail::GameTreeStrapSink> ts_sink;
            if (cfg.treestrap_enabled && !cfg.gen0_bootstrap && cfg.treestrap_max_per_game > 0) {
                ts_col = std::make_unique<search::TreeStrapCollector>();
                ts_col->min_depth    = std::max(1, cfg.treestrap_min_depth);
                ts_col->max_per_move = std::max<size_t>(16u, static_cast<size_t>(cfg.treestrap_max_per_game) / 2u);
                ts_col->rng_state    = cfg.seed ^ (0x72EE572A9ULL * static_cast<uint64_t>(tid + 1));
                ts_sink = std::make_unique<detail::GameTreeStrapSink>();
                ts_samples.reserve(static_cast<size_t>(cfg.treestrap_max_per_game));
            }
            SelfPlayStats st{};

            while (true) {
                const int gid = next_game.fetch_add(1, std::memory_order_relaxed);
                if (gid >= total_games) break;

                int last_off = -1;
                ts_samples.clear();
                if (cfg.gen0_bootstrap) {
                    detail::play_gen0_game(tt, tt_gen, cfg, rng, samples, st);
                } else {
                    detail::play_search_game<Eval>(
                        engine, tt, tt_gen, cfg, rng, samples, last_off, st,
                        ts_col.get(), ts_sink.get(), &ts_samples
                    );
                }

                if (!samples.empty()) {
                    detail::accumulate_stats<Eval>(samples, st);
                    ring_buf.append_game(samples, last_off);
                }
                if (!ts_samples.empty()) {
                    ring_buf.append_treestrap_samples(ts_samples);
                    st.samples_written   += ts_samples.size();
                    st.treestrap_samples += ts_samples.size();
                }
                ++st.games_completed;
            }
            t_stats[static_cast<size_t>(tid)] = st;
        });
    }

    for (auto& th : workers) th.join();
    const auto t1 = std::chrono::steady_clock::now();

    SelfPlayStats total{};
    total.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    for (const auto& s : t_stats) {
        total.games_completed   += s.games_completed;
        total.samples_written   += s.samples_written;
        total.total_nodes       += s.total_nodes;
        total.pass_samples      += s.pass_samples;
        total.offpolicy_samples += s.offpolicy_samples;
        total.exact_samples     += s.exact_samples;
        total.treestrap_samples += s.treestrap_samples;
    }
    return total;
}

} // namespace p2c::train
