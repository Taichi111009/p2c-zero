#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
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
            int candidates[MAX_MOVES];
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

// =============================================================================
// Phase B: Asymmetric DCR Self-Play + VarOpen + ForkQueue + EG18 TD(lambda) + PV1/PV2 Leaves
// =============================================================================

struct ForkPosition {
    uint64_t P            = 0;
    uint64_t O            = 0;
    uint8_t  ply          = 0;
    bool     stm_is_black = true;
    float    regret       = 0.0f;
    uint64_t key          = 0ULL;
    size_t   slot_id      = 0u;
};

class ForkQueue {
public:
    static constexpr size_t kMaxCap = 65536u;
    static constexpr size_t kPrbCap = 16384u;

    void push(uint64_t P, uint64_t O, int ply, bool stm_is_black) {
        std::lock_guard<std::mutex> lk(mtx_);
        const uint8_t cply = static_cast<uint8_t>(std::clamp(ply, 0, 59));
        const uint64_t key = hash_board(P, O);
        if (buf_.size() < kMaxCap) {
            const size_t slot_id = buf_.size();
            buf_.push_back(ForkPosition{P, O, cply, stm_is_black, 0.0f, key, slot_id});
        } else {
            buf_[write_pos_] = ForkPosition{P, O, cply, stm_is_black, 0.0f, key, write_pos_};
            write_pos_ = (write_pos_ + 1u) % kMaxCap;
        }
    }

    void push_regret(uint64_t P, uint64_t O, int ply, bool stm_is_black, float regret) {
        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t key = hash_board(P, O);
        const size_t start = (buf_.size() > 64u) ? (buf_.size() - 64u) : 0u;
        for (size_t i = buf_.size(); i > start; --i) {
            if (buf_[i - 1u].key == key) {
                buf_[i - 1u].regret = 0.65f * buf_[i - 1u].regret + 0.35f * regret;
                return;
            }
        }
        const uint8_t cply = static_cast<uint8_t>(std::clamp(ply, 0, 59));
        if (buf_.size() < kPrbCap) {
            const size_t idx = buf_.size();
            buf_.push_back(ForkPosition{P, O, cply, stm_is_black, regret, key, idx});
            return;
        }
        auto next_rand = [&]() noexcept -> uint64_t {
            uint64_t z = (rng_state_ += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        size_t min_idx = static_cast<size_t>(next_rand() % static_cast<uint64_t>(buf_.size()));
        for (int k = 1; k < 16; ++k) {
            const size_t idx = static_cast<size_t>(next_rand() % static_cast<uint64_t>(buf_.size()));
            if (buf_[idx].regret < buf_[min_idx].regret) {
                min_idx = idx;
            }
        }
        if (regret > buf_[min_idx].regret) {
            buf_[min_idx] = ForkPosition{P, O, cply, stm_is_black, regret, key, min_idx};
        }
    }

    template <typename Rng>
    bool sample_regret(ForkPosition& out, Rng& rng, float tau = 2.0f) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (buf_.empty()) return false;
        const size_t K = std::min<size_t>(16u, buf_.size());
        size_t cand[16]{};
        double w[16]{};
        double sum_w = 0.0;
        const double inv_tau = 1.0 / static_cast<double>(std::max(tau, 0.25f));
        for (size_t i = 0; i < K; ++i) {
            const size_t idx = static_cast<size_t>(rng.next() % static_cast<uint64_t>(buf_.size()));
            cand[i] = idx;
            const double r = std::min(static_cast<double>(buf_[idx].regret), 16.0);
            w[i] = std::exp(r * inv_tau);
            sum_w += w[i];
        }
        double u = rng.next_unit() * sum_w;
        size_t sel = cand[K - 1u];
        for (size_t i = 0; i < K; ++i) {
            u -= w[i];
            if (u <= 0.0) {
                sel = cand[i];
                break;
            }
        }
        out = buf_[sel];
        out.slot_id = sel;
        out.key = buf_[sel].key;
        return true;
    }

    void update_regret_ema(size_t slot_id, uint64_t key, float new_regret, float alpha = 0.35f) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (slot_id < buf_.size() && buf_[slot_id].key == key) {
            buf_[slot_id].regret = (1.0f - alpha) * buf_[slot_id].regret + alpha * new_regret;
        }
    }

    template <typename Rng>
    bool pop_random(ForkPosition& out, Rng& rng) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (buf_.empty()) return false;
        const size_t idx = static_cast<size_t>(rng.next() % static_cast<uint64_t>(buf_.size()));
        out = buf_[idx];
        buf_[idx] = buf_.back();
        buf_.pop_back();
        if (idx < buf_.size()) buf_[idx].slot_id = idx;
        if (write_pos_ > buf_.size()) write_pos_ = 0u;
        return true;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return buf_.size();
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mtx_);
        buf_.clear();
        write_pos_ = 0u;
    }

private:
    mutable std::mutex mtx_;
    std::vector<ForkPosition> buf_;
    size_t write_pos_ = 0u;
    uint64_t rng_state_ = 0x9E3779B97F4A7C15ULL;
};

class PfspTracker {
public:
    struct Entry {
        double wins   = 2.0; // Laplace prior
        double draws  = 0.0;
        double losses = 2.0;
    };

    explicit PfspTracker(size_t n = 0) : entries_(n) {}

    size_t size() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return entries_.size();
    }

    template <typename Rng>
    size_t sample_opponent(Rng& rng, float power = 2.0f) const {
        std::vector<Entry> snap;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            snap = entries_;
        }
        const size_t N = snap.size();
        if (N <= 1u) return 0u;
        std::vector<double> f_hard(N, 0.0);
        std::vector<double> f_var(N, 0.0);
        double sum_hard = 0.0;
        double sum_var  = 0.0;
        const double pwr = static_cast<double>(std::max(power, 0.0f));
        for (size_t j = 0; j < N; ++j) {
            const double tot = std::max(1.0, snap[j].wins + snap[j].draws + snap[j].losses);
            const double omega = (snap[j].wins + 0.5 * snap[j].draws) / tot;
            const double fh = std::pow(std::max(0.0, 1.0 - omega), pwr);
            const double fv = std::max(0.0, omega * (1.0 - omega));
            f_hard[j] = fh;
            f_var[j]  = fv;
            sum_hard += fh;
            sum_var  += fv;
        }
        const double inv_n = 1.0 / static_cast<double>(N);
        double u = rng.next_unit();
        for (size_t j = 0; j < N; ++j) {
            const double ph = (sum_hard > 0.0) ? (f_hard[j] / sum_hard) : inv_n;
            const double pv = (sum_var > 0.0)  ? (f_var[j] / sum_var)   : inv_n;
            const double pj = 0.05 * inv_n + 0.95 * (0.5 * ph + 0.5 * pv);
            u -= pj;
            if (u <= 0.0) return j;
        }
        return N - 1u;
    }

    void record_result(size_t idx, double champ_diff) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (idx >= entries_.size()) return;
        if (champ_diff > 0.0) {
            entries_[idx].wins += 1.0;
        } else if (champ_diff < 0.0) {
            entries_[idx].losses += 1.0;
        } else {
            entries_[idx].draws += 1.0;
        }
    }

    std::vector<Entry> snapshot() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return entries_;
    }

private:
    mutable std::mutex mtx_;
    std::vector<Entry> entries_;
};

struct DcrTraceEntry {
    uint64_t P               = 0;
    uint64_t O               = 0;
    uint8_t  ply             = 0;
    bool     stm_is_black    = true;
    bool     is_deep         = false;
    bool     offpolicy_after = false;
    int      deep_score128   = 0;
    uint8_t  depth_eff       = 0;
    uint8_t  flags           = 0;
    uint8_t  lambda_q8       = 0;
    uint16_t weight_q8       = 256u;
    int16_t  td_anchor_q8    = 0;
};

inline uint8_t dcr_root_lambda_q8(int ply) noexcept {
    double lam = 0.0;
    if (ply <= 24) {
        lam = 0.55;
    } else if (ply <= 41) {
        lam = 0.55 - 0.40 * (static_cast<double>(ply - 24) / 17.0);
    } else {
        lam = 0.0;
    }
    return static_cast<uint8_t>(std::clamp<long>(std::lround(lam * 255.0), 0L, 255L));
}

// Backward pass-aware TD(lambda) return computation from the eg=18 exact anchor.
inline void backfill_dcr_td_lambda(std::vector<DcrTraceEntry>& trace,
                                   double eg_anchor_diff,
                                   bool eg_stm_is_black,
                                   double td_lambda) noexcept {
    double G = eg_anchor_diff;
    bool next_stm = eg_stm_is_black;
    bool has_offpolicy_downstream = false;

    for (int i = static_cast<int>(trace.size()) - 1; i >= 0; --i) {
        auto& cur = trace[static_cast<size_t>(i)];
        const double r = (cur.stm_is_black == next_stm) ? 1.0 : -1.0;
        const double g_cur = r * G;

        if (!cur.is_deep) {
            G = g_cur;
            if (cur.offpolicy_after) {
                has_offpolicy_downstream = true;
            }
        } else {
            const double v_deep = static_cast<double>(cur.deep_score128) / static_cast<double>(SCORE_UNIT);
            if (has_offpolicy_downstream || cur.offpolicy_after) {
                cur.flags = static_cast<uint8_t>(cur.flags | S32_OFFPOLICY_TRUNC);
                cur.lambda_q8 = 255u;
                cur.td_anchor_q8 = score128_to_q8(cur.deep_score128);
                G = v_deep;
                has_offpolicy_downstream = false;
            } else {
                cur.td_anchor_q8 = discs_to_q8(g_cur);
                G = (1.0 - td_lambda) * v_deep + td_lambda * g_cur;
            }
        }
        next_stm = cur.stm_is_black;
    }
}

// Raw final disc difference backfill (no TD(lambda) blending; truncates entries at/before off-policy deviation or early abort).
inline void backfill_dcr_raw_final(std::vector<DcrTraceEntry>& trace,
                                   double eg_anchor_diff,
                                   bool eg_stm_is_black,
                                   bool force_trunc) noexcept {
    bool saw_offpolicy = force_trunc;
    for (int i = static_cast<int>(trace.size()) - 1; i >= 0; --i) {
        auto& cur = trace[static_cast<size_t>(i)];
        if (cur.offpolicy_after) {
            saw_offpolicy = true;
        }
        if (!cur.is_deep) continue;
        if (saw_offpolicy) {
            cur.flags = static_cast<uint8_t>(cur.flags | S32_OFFPOLICY_TRUNC);
            cur.lambda_q8 = 255u;
            cur.td_anchor_q8 = score128_to_q8(cur.deep_score128);
        } else {
            const double signed_final = (cur.stm_is_black == eg_stm_is_black)
                ? eg_anchor_diff : -eg_anchor_diff;
            cur.td_anchor_q8 = discs_to_q8(signed_final);
        }
    }
}

struct DcrSelfPlayConfig {
    int      num_threads       = 4;
    int      num_games         = 1000;
    size_t   tt_mb_per_thread  = 64;
    int      d_fast            = 5;
    int      d_mid             = 10;
    float    p_mid             = 0.0f;
    float    d_mid_mpc_t       = 1.65f;
    int      d_deep            = 8;
    bool     d_deep_mpc        = false;
    float    d_deep_mpc_t      = 2.4f;
    float    mpc_t_base        = 1.55f;
    bool     mpc_dyn_t         = true;
    float    p_deep            = 0.25f;
    int      eg_anchor_empties = 18;
    float    td_lambda         = 0.75f;
    float    fork_prob         = 0.25f;
    float    pool_prob         = 0.20f;
    bool     leaf_research     = true;
    bool     fast_gate         = false;
    float       fast_gate_mult      = 2.5f;
    bool     disable_lmr       = true;
    int      ood_leaves_per_game = 0;
    int      fast_tie_margin   = 19;   // ~0.15 disc tie-break on d_fast moves
    float    sigma_p90_mult    = 1.35f;
    float    sigma_p90_thresh  = 0.0f; // >0 overrides mpc mean_leaf_sigma * sigma_p90_mult
    bool     clean_v3          = false; // Clean Self-Play v3 mode
    int      early_abort_diff  = 28;    // |v_search| >= early_abort_diff discs (2 consec) -> early abort
    bool     reuse_eg_tt       = false; // Reuse TT across endgame playout (auto-true in clean_v3)
    bool     raw_td_target     = false; // Store raw v_final in td_anchor_q8 (auto-true in clean_v3)
    bool     clean_v4          = false; // Clean Self-Play v4 mode (close 2nd-best dev + 1-ply sibling PairRank)
    float    deviate_prob      = 0.30f; // Probability of close 2nd-best deviation per game (v4)
    int      deviate_max_gap_disc = 2;  // Max score gap in discs for close 2nd-best deviation (v4)
    float    pair_prob         = 0.25f; // Probability of recording 1-ply sibling PairRank pair on close midgame (v4)
    bool     clean_v5          = false; // Wide-Diversity Clean Self-Play v5 (6..44 open + eg OOD probe)
    int      min_record_ply    = 0;     // Skip recording midgame root/pair samples with ply < min_record_ply
    bool     eg_ood_probe      = false; // Warm-TT endgame OOD branch probe (auto-true in clean_v5/v6)
    float    eg_ood_prob       = 0.35f; // Trigger probability at eg_ood empties
    bool     clean_v6          = false; // Phase E19-B: Strict Tabula-Rasa Clean Self-Play v6
    int      mid_ood_depth     = 8;     // Midgame 1-ply OOD branch search depth (v6)
    float    mid_ood_mpc_t     = 1.80f; // Midgame OOD MPC t (v6)
    int      pv_leaf_depth     = 6;     // PV1/PV2 leaf MPC-off re-search depth (v6)
    int      pv_leaves_per_game = 2;    // Max PV leaves recorded per game (v6)
    uint16_t gen_id            = 0;
    uint64_t seed              = 0xD0C20001ULL;
    bool     mid_mpc_d3        = true;
    int      mo_1ply_top_k     = 5;
    int      etc_min_depth     = 6;
    bool     use_rgsc          = false; // E25-1: Prioritized Regret Buffer restart & EMA decay
    float    rgsc_tau          = 2.0f;  // E25-1: PRB softmax temperature (discs)
    float    rgsc_min_regret   = 3.0f;  // E25-1: min |v_search - y_final| (discs) to insert into PRB
    float    rgsc_ema_alpha    = 0.35f; // E25-1: EMA decay alpha on PRB revisit
    bool     use_pfsp          = false; // E25-2: PFSP opponent sampling over pool_engines
    float    pfsp_power        = 2.0f;  // E25-2: (1 - winrate)^p exponent
    int      ts_per_move       = 0;     // E25-3: TreeStrap(alpha-beta) interior nodes per deep/mid move (0 = OFF)
    int      ts_min_depth      = 4;     // E25-3: min search depth for TreeStrap collector
    int      ts_max_per_game   = 24;    // E25-3: cap TreeStrap samples per game
    bool     record_ownership  = false; // E31: record 64-sq terminal ownership into .own sidecar
    std::shared_ptr<const eval::EndgameMoEval> mo_eval;
    std::shared_ptr<const eval::MidMoEval>     mid_mo_eval;
};

struct DcrSelfPlayStats {
    uint64_t games_completed   = 0;
    uint64_t samples_written   = 0;
    uint64_t total_nodes       = 0;
    uint64_t deep_root_samples = 0;
    uint64_t leaf_samples      = 0;
    uint64_t ood_leaf_samples  = 0;
    uint64_t pair_count        = 0;
    uint64_t exact_samples     = 0;
    uint64_t eg_ood_samples    = 0;
    uint64_t fork_starts       = 0;
    uint64_t pool_games        = 0;
    uint64_t pass_samples      = 0;
    uint64_t ts_samples        = 0;
    uint64_t rgsc_inserts      = 0;
    uint64_t own_samples       = 0;
    double   elapsed_sec       = 0.0;
    std::vector<PfspTracker::Entry> pfsp_snapshot;

    double games_per_sec() const noexcept {
        return (elapsed_sec > 0.0) ? (static_cast<double>(games_completed) / elapsed_sec) : 0.0;
    }
    double samples_per_sec() const noexcept {
        return (elapsed_sec > 0.0) ? (static_cast<double>(samples_written) / elapsed_sec) : 0.0;
    }
};

namespace detail {

inline int sample_varopen_plies(Rng64& rng) noexcept {
    const double u = rng.next_unit();
    if (u < 0.60) {
        return static_cast<int>(rng.next() % 13ULL);          // U[0, 12]
    }
    if (u < 0.90) {
        return 13 + static_cast<int>(rng.next() % 12ULL);     // U[13, 24]
    }
    return 25 + static_cast<int>(rng.next() % 10ULL);         // U[25, 34]
}

inline int sample_clean_v3_open_plies(Rng64& rng, bool& out_is_deep_open) noexcept {
    const double u = rng.next_unit();
    if (u < 0.70) {
        out_is_deep_open = false;
        return 6 + static_cast<int>(rng.next() % 11ULL);      // U[6, 16] (70%)
    }
    if (u < 0.90) {
        out_is_deep_open = true;
        return 17 + static_cast<int>(rng.next() % 10ULL);     // U[17, 26] (20%)
    }
    out_is_deep_open = false;
    return static_cast<int>(rng.next() % 6ULL);               // U[0, 5] (10%)
}

inline int sample_clean_v5_open_plies(Rng64& rng, int& out_band) noexcept {
    const double u = rng.next_unit();
    if (u < 0.30) {
        out_band = 0;
        return 6 + static_cast<int>(rng.next() % 11ULL);      // U[6, 16] (30%)
    }
    if (u < 0.70) {
        out_band = 1;
        return 17 + static_cast<int>(rng.next() % 14ULL);     // U[17, 30] (40%)
    }
    out_band = 2;
    return 31 + static_cast<int>(rng.next() % 14ULL);         // U[31, 44] (30%)
}

inline int sample_clean_v6_open_plies(Rng64& rng, int& out_band) noexcept {
    const double u = rng.next_unit();
    if (u < 0.50) {
        out_band = 0;
        return 6 + static_cast<int>(rng.next() % 11ULL);      // U[6, 16] (50%)
    }
    if (u < 0.85) {
        out_band = 1;
        return 17 + static_cast<int>(rng.next() % 10ULL);     // U[17, 26] (35%)
    }
    out_band = 2;
    return 27 + static_cast<int>(rng.next() % 8ULL);          // U[27, 34] (15%)
}

template <typename Eval>
inline void play_dcr_game(search::SearchEngine<Eval>& champ_engine,
                          search::TranspositionTable& tt,
                          uint8_t& tt_gen,
                          const Eval& champ_eval,
                          const std::vector<std::unique_ptr<search::SearchEngine<Eval>>>& pool_engines,
                          search::TranspositionTable* pool_tt,
                          const search::MpcTable* mpc,
                          ForkQueue* fork_queue,
                          const DcrSelfPlayConfig& cfg,
                          Rng64& rng,
                          std::vector<Sample32>& out_singles,
                          std::vector<std::pair<Sample32, Sample32>>& out_pairs,
                          std::vector<Ownership16>& out_single_owns,
                          DcrSelfPlayStats& worker_stats,
                          PfspTracker* pfsp = nullptr,
                          search::TreeStrapCollector* ts_col_ptr = nullptr) {
    out_singles.clear();
    out_pairs.clear();
    out_single_owns.clear();
    out_singles.reserve(64);
    out_pairs.reserve(16);
    out_single_owns.reserve(64);
    std::vector<std::pair<size_t, bool>> exact_onpolicy_slots;
    exact_onpolicy_slots.reserve(32);

    std::vector<DcrTraceEntry> trace;
    trace.reserve(64);

    Eval local_ev = champ_eval;
    Board b = Board::initial();
    int ply = 0;
    bool stm_is_black = true;
    bool is_fork = false;
    bool from_prb = false;
    size_t prb_slot = 0u;
    uint64_t prb_key = 0ULL;
    bool prb_start_stm = true;
    bool has_prb_start_score = false;
    int prb_start_score128 = 0;
    int ts_recorded = 0;
    std::unique_ptr<search::TreeStrapCollector> local_ts_col;
    if (ts_col_ptr == nullptr && cfg.ts_per_move > 0) {
        local_ts_col = std::make_unique<search::TreeStrapCollector>();
        ts_col_ptr = local_ts_col.get();
    }
    if (ts_col_ptr != nullptr) {
        ts_col_ptr->rng_state = rng.next() | 1ULL;
    }
    int n_rand = 0;
    int consec_pass = 0;

    if (cfg.clean_v6) {
        // 1) Tactical ForkQueue / RGSC PRB start (default fork_prob=0.20)
        if (fork_queue != nullptr && cfg.fork_prob > 0.0f &&
            rng.next_unit() < static_cast<double>(cfg.fork_prob)) {
            ForkPosition fp{};
            if (cfg.use_rgsc && fork_queue->sample_regret(fp, rng, cfg.rgsc_tau)) {
                b = Board{fp.P, fp.O};
                ply = static_cast<int>(fp.ply);
                stm_is_black = fp.stm_is_black;
                is_fork = true;
                from_prb = true;
                prb_slot = fp.slot_id;
                prb_key = fp.key;
                prb_start_stm = fp.stm_is_black;
                ++worker_stats.fork_starts;
            } else if (!cfg.use_rgsc && fork_queue->pop_random(fp, rng)) {
                b = Board{fp.P, fp.O};
                ply = static_cast<int>(fp.ply);
                stm_is_black = fp.stm_is_black;
                is_fork = true;
                ++worker_stats.fork_starts;

                // Force divergence from parent main line by playing a close 1-ply alternative move
                const uint64_t fmoves = bb::get_moves(b.P, b.O);
                if (b.empties() > cfg.eg_anchor_empties && bb::popcount(fmoves) >= 2) {
                    struct Cand { int sq; int sc; };
                    Cand cands[MAX_MOVES];
                    int nc = 0;
                    uint64_t m = fmoves;
                    while (m) {
                        const int sq = bb::ctz(m);
                        m &= (m - 1ULL);
                        const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
                        const Board nb = apply_move(b, sq, fl);
                        const int sc = -local_ev.evaluate_stateless_fast(
                            nb.P, nb.O, std::clamp(ply + 1, 0, 59)).score;
                        cands[nc++] = Cand{sq, sc};
                    }
                    std::sort(cands, cands + nc, [](const Cand& a, const Cand& c) { return a.sc > c.sc; });
                    const int pick_idx = (nc >= 3 && (rng.next() & 1ULL) == 1ULL) ? 2 : 1;
                    const int div_sq = cands[pick_idx].sq;
                    const uint64_t div_fl = bb::calc_flip(b.P, b.O, div_sq);
                    b = apply_move(b, div_sq, div_fl);
                    stm_is_black = !stm_is_black;
                    ++ply;
                }
            }
        }
        // 2) Realistic 3-band opening when ForkQueue did not trigger
        if (!is_fork) {
            int open_band = 0;
            n_rand = sample_clean_v6_open_plies(rng, open_band);
            const int max_attempts = (open_band == 0) ? 1 : 5;
            const int max_abs_eval = (open_band == 1) ? (16 * SCORE_UNIT) : (18 * SCORE_UNIT);
            for (int attempt = 0; attempt < max_attempts; ++attempt) {
                b = Board::initial();
                ply = 0;
                stm_is_black = true;
                consec_pass = 0;
                for (int rstep = 0; rstep < n_rand && consec_pass < 2; ) {
                    const int empties = b.empties();
                    if (empties <= cfg.eg_anchor_empties || empties == 0) break;
                    const uint64_t moves = bb::get_moves(b.P, b.O);
                    if (moves == 0ULL) {
                        if (bb::get_moves(b.O, b.P) == 0ULL) {
                            consec_pass = 2;
                            break;
                        }
                        b = apply_pass(b);
                        stm_is_black = !stm_is_black;
                        ++consec_pass;
                        continue;
                    }
                    consec_pass = 0;
                    const int sq = pick_random_legal_sq(moves, rng);
                    const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
                    b = apply_move(b, sq, fl);
                    stm_is_black = !stm_is_black;
                    ++ply;
                    ++rstep;
                }
                if (open_band == 0) break;
                if (consec_pass < 2 && b.empties() > cfg.eg_anchor_empties) {
                    const auto eo = local_ev.evaluate_stateless(b.P, b.O, std::clamp(ply, 0, 59));
                    if (std::abs(eo.score) <= max_abs_eval) break;
                }
            }
        }
    } else if (cfg.clean_v5) {
        int open_band = 0;
        n_rand = sample_clean_v5_open_plies(rng, open_band);
        const int max_attempts = (open_band == 0) ? 1 : 5;
        const int max_abs_eval = (open_band == 1) ? (18 * SCORE_UNIT) : (24 * SCORE_UNIT);
        for (int attempt = 0; attempt < max_attempts; ++attempt) {
            b = Board::initial();
            ply = 0;
            stm_is_black = true;
            consec_pass = 0;
            for (int rstep = 0; rstep < n_rand && consec_pass < 2; ) {
                const int empties = b.empties();
                if (empties <= 10 || empties == 0) break;
                const uint64_t moves = bb::get_moves(b.P, b.O);
                if (moves == 0ULL) {
                    if (bb::get_moves(b.O, b.P) == 0ULL) {
                        consec_pass = 2;
                        break;
                    }
                    b = apply_pass(b);
                    stm_is_black = !stm_is_black;
                    ++consec_pass;
                    continue;
                }
                consec_pass = 0;
                const int sq = pick_random_legal_sq(moves, rng);
                const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
                b = apply_move(b, sq, fl);
                stm_is_black = !stm_is_black;
                ++ply;
                ++rstep;
            }
            if (open_band == 0) break;
            if (consec_pass < 2 && b.empties() > 10) {
                const auto eo = local_ev.evaluate_stateless(b.P, b.O, std::clamp(ply, 0, 59));
                if (std::abs(eo.score) <= max_abs_eval) break;
            }
        }
    } else if (cfg.clean_v3 || cfg.clean_v4) {
        bool is_deep_open = false;
        n_rand = sample_clean_v3_open_plies(rng, is_deep_open);
        const int max_attempts = is_deep_open ? 5 : 1; // initial + up to 4 retries for U[17, 26]
        for (int attempt = 0; attempt < max_attempts; ++attempt) {
            b = Board::initial();
            ply = 0;
            stm_is_black = true;
            consec_pass = 0;
            for (int rstep = 0; rstep < n_rand && consec_pass < 2; ) {
                const int empties = b.empties();
                if (empties <= cfg.eg_anchor_empties || empties == 0) break;
                const uint64_t moves = bb::get_moves(b.P, b.O);
                if (moves == 0ULL) {
                    if (bb::get_moves(b.O, b.P) == 0ULL) {
                        consec_pass = 2;
                        break;
                    }
                    b = apply_pass(b);
                    stm_is_black = !stm_is_black;
                    ++consec_pass;
                    continue;
                }
                consec_pass = 0;
                const int sq = pick_random_legal_sq(moves, rng);
                const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
                b = apply_move(b, sq, fl);
                stm_is_black = !stm_is_black;
                ++ply;
                ++rstep;
            }
            if (!is_deep_open) break;
            if (consec_pass < 2 && b.empties() > cfg.eg_anchor_empties) {
                const auto eo = local_ev.evaluate_stateless(b.P, b.O, std::clamp(ply, 0, 59));
                if (std::abs(eo.score) <= 16 * SCORE_UNIT) break;
            }
        }
    } else {
        if (fork_queue != nullptr && cfg.fork_prob > 0.0f && rng.next_unit() < static_cast<double>(cfg.fork_prob)) {
            ForkPosition fp{};
            if (fork_queue->pop_random(fp, rng)) {
                b = Board{fp.P, fp.O};
                ply = static_cast<int>(fp.ply);
                stm_is_black = fp.stm_is_black;
                is_fork = true;
                ++worker_stats.fork_starts;
            }
        }

        if (!is_fork) {
            n_rand = sample_varopen_plies(rng);
            for (int rstep = 0; rstep < n_rand && consec_pass < 2; ) {
                const int empties = b.empties();
                if (empties <= cfg.eg_anchor_empties || empties == 0) break;
                const uint64_t moves = bb::get_moves(b.P, b.O);
                if (moves == 0ULL) {
                    if (bb::get_moves(b.O, b.P) == 0ULL) {
                        consec_pass = 2;
                        break;
                    }
                    b = apply_pass(b);
                    stm_is_black = !stm_is_black;
                    ++consec_pass;
                    continue;
                }
                consec_pass = 0;
                const int sq = pick_random_legal_sq(moves, rng);
                const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
                b = apply_move(b, sq, fl);
                stm_is_black = !stm_is_black;
                ++ply;
                ++rstep;
            }
        }
    }

    bool use_pool = false;
    bool pool_plays_black = false;
    size_t pool_idx = 0u;
    search::SearchEngine<Eval>* opp_engine = nullptr;
    if (!from_prb && (cfg.clean_v6 || (!cfg.clean_v3 && !cfg.clean_v4 && !cfg.clean_v5)) && !pool_engines.empty() && cfg.pool_prob > 0.0f && rng.next_unit() < static_cast<double>(cfg.pool_prob)) {
        use_pool = true;
        pool_plays_black = ((rng.next() & 1ULL) == 0ULL);
        pool_idx = (cfg.use_pfsp && pfsp != nullptr)
            ? pfsp->sample_opponent(rng, cfg.pfsp_power)
            : static_cast<size_t>(rng.next() % static_cast<uint64_t>(pool_engines.size()));
        opp_engine = pool_engines[pool_idx].get();
        if (pool_tt != nullptr) pool_tt->clear();
        ++worker_stats.pool_games;
    }

    search::SearchConfig fast_cfg{};
    fast_cfg.max_depth             = cfg.d_fast;
    fast_cfg.endgame_exact_empties = cfg.eg_anchor_empties;
    fast_cfg.time_limit_ms         = 0;
    fast_cfg.num_threads           = 1;
    fast_cfg.mpc_enabled           = (mpc != nullptr);
    fast_cfg.mpc_dyn_t             = cfg.mpc_dyn_t;
    fast_cfg.mpc_t_base            = cfg.mpc_t_base;
    fast_cfg.mpc_level             = (mpc != nullptr) ? 1u : 0u;
    fast_cfg.fast_gate             = cfg.fast_gate;
    fast_cfg.fast_gate_mult        = cfg.fast_gate_mult;
    fast_cfg.disable_lmr           = cfg.disable_lmr;
    fast_cfg.mid_mpc_d3            = cfg.mid_mpc_d3;
    fast_cfg.mo_1ply_top_k         = cfg.mo_1ply_top_k;
    fast_cfg.etc_min_depth         = cfg.etc_min_depth;

    search::SearchConfig mid_cfg{};
    mid_cfg.max_depth             = cfg.d_mid;
    mid_cfg.endgame_exact_empties = cfg.eg_anchor_empties;
    mid_cfg.time_limit_ms         = 0;
    mid_cfg.num_threads           = 1;
    mid_cfg.mpc_enabled           = (mpc != nullptr);
    mid_cfg.mpc_dyn_t             = cfg.mpc_dyn_t;
    mid_cfg.mpc_t_base            = cfg.d_mid_mpc_t;
    mid_cfg.mpc_level             = mid_cfg.mpc_enabled ? 1u : 0u;
    mid_cfg.fast_gate             = cfg.fast_gate;
    mid_cfg.fast_gate_mult        = cfg.fast_gate_mult;
    mid_cfg.disable_lmr           = cfg.disable_lmr;
    mid_cfg.mid_mpc_d3            = cfg.mid_mpc_d3;
    mid_cfg.mo_1ply_top_k         = cfg.mo_1ply_top_k;
    mid_cfg.etc_min_depth         = cfg.etc_min_depth;

    search::SearchConfig deep_cfg{};
    deep_cfg.max_depth             = cfg.d_deep;
    deep_cfg.endgame_exact_empties = cfg.eg_anchor_empties;
    deep_cfg.time_limit_ms         = 0;
    deep_cfg.num_threads           = 1;
    deep_cfg.mpc_enabled           = (cfg.d_deep_mpc && mpc != nullptr);
    deep_cfg.mpc_dyn_t             = cfg.mpc_dyn_t;
    deep_cfg.mpc_t_base            = cfg.d_deep_mpc_t;
    deep_cfg.mpc_level             = deep_cfg.mpc_enabled ? 1u : 0u;
    deep_cfg.fast_gate             = cfg.fast_gate;
    deep_cfg.fast_gate_mult        = cfg.fast_gate_mult;
    deep_cfg.disable_lmr           = cfg.disable_lmr;
    deep_cfg.mid_mpc_d3            = cfg.mid_mpc_d3;
    deep_cfg.mo_1ply_top_k         = cfg.mo_1ply_top_k;
    deep_cfg.etc_min_depth         = cfg.etc_min_depth;

    bool has_eg_anchor = false;
    double eg_anchor_diff = 0.0;
    bool eg_anchor_stm = stm_is_black;
    int ood_recorded = 0;
    bool early_aborted = false;

    if (cfg.clean_v6) {
        const bool want_deviate = (cfg.deviate_prob > 0.0f) &&
                                  (rng.next_unit() < static_cast<double>(cfg.deviate_prob));
        const int dev_lo = std::max(12, is_fork ? ply : n_rand);
        const int dev_hi = 38;
        const int deviate_ply = (dev_lo <= dev_hi)
            ? (dev_lo + static_cast<int>(rng.next() % static_cast<uint64_t>(dev_hi - dev_lo + 1)))
            : (dev_hi + 1);
        bool deviated = false;
        int consec_lopsided = 0;
        int pv_leaves_recorded = 0;

        // Phase E19-B: Strict Tabula-Rasa Clean Self-Play v6 Midgame phase
        while (consec_pass < 2) {
            const int empties = b.empties();
            if (empties == 0 || empties <= cfg.eg_anchor_empties) break;

            const uint64_t moves = bb::get_moves(b.P, b.O);
            if (moves == 0ULL) {
                if (bb::get_moves(b.O, b.P) == 0ULL) {
                    consec_pass = 2;
                    break;
                }
                b = apply_pass(b);
                stm_is_black = !stm_is_black;
                ++consec_pass;
                continue;
            }
            consec_pass = 0;

            // Opponent pool turn: play mid_cfg move without recording (prevents label contamination)
            const bool opp_turn = use_pool && (stm_is_black == pool_plays_black);
            if (opp_turn) {
                const auto ores = opp_engine->search(b.P, b.O, std::clamp(ply, 0, 59), mid_cfg);
                worker_stats.total_nodes += ores.nodes;

                DcrTraceEntry te{};
                te.P               = b.P;
                te.O               = b.O;
                te.ply             = static_cast<uint8_t>(std::clamp(ply, 0, 59));
                te.stm_is_black    = stm_is_black;
                te.is_deep         = false;
                te.offpolicy_after = true;
                trace.push_back(te);

                int opp_sq = ores.best_move;
                if (opp_sq < 0 || opp_sq >= 64 || !((moves >> opp_sq) & 1ULL)) {
                    opp_sq = bb::ctz(moves);
                }
                const uint64_t fl = bb::calc_flip(b.P, b.O, opp_sq);
                b = apply_move(b, opp_sq, fl);
                stm_is_black = !stm_is_black;
                ++ply;
                continue;
            }

            const bool use_deep = (cfg.p_deep > 0.0f) && (rng.next_unit() < static_cast<double>(cfg.p_deep));
            const auto& active_cfg = use_deep ? deep_cfg : mid_cfg;
            const bool want_pv_leaf = (cfg.pv_leaves_per_game > 0) &&
                                      (pv_leaves_recorded < cfg.pv_leaves_per_game) &&
                                      use_deep && (ply >= 14 && ply <= 36);

            int root_score = 0;
            int best_sq = MOVE_NONE;
            int used_depth = active_cfg.max_depth;
            if (want_pv_leaf) {
                const auto dres = champ_engine.search_root_dcr_with_leaves(
                    b.P, b.O, std::clamp(ply, 0, 59), active_cfg, true);
                worker_stats.total_nodes += dres.nodes;
                root_score = dres.best_score;
                best_sq    = dres.best_move;
                used_depth = (dres.completed_depth > 0) ? dres.completed_depth : active_cfg.max_depth;

                auto record_pv_leaf = [&](const search::DcrLeafInfo& lf) {
                    if (pv_leaves_recorded >= cfg.pv_leaves_per_game) return;
                    if (lf.P == 0ULL && lf.O == 0ULL) return;
                    const int lf_ply = std::clamp(lf.ply, 0, 59);
                    if (lf_ply < cfg.min_record_ply) return;
                    const int l_sc = champ_engine.eval_leaf_depth_mpcoff(
                        lf.P, lf.O, lf_ply, cfg.pv_leaf_depth, cfg.eg_anchor_empties,
                        worker_stats.total_nodes, 0.0f);
                    const int l_emp = 64 - bb::popcount(lf.P | lf.O);
                    Sample32 ls{};
                    ls.P            = lf.P;
                    ls.O            = lf.O;
                    ls.leaf_val_q8  = score128_to_q8(l_sc);
                    ls.td_anchor_q8 = ls.leaf_val_q8;
                    ls.root_q_q8    = ls.leaf_val_q8;
                    ls.weight_q8    = 256u;
                    ls.ply          = static_cast<uint8_t>(lf_ply);
                    // No S32_IS_LEAF_RESEARCH: avoids 0.15x d4-leaf decay in trainer
                    ls.flags        = static_cast<uint8_t>(S32_OFFPOLICY_TRUNC | S32_IS_FORK);
                    ls.depth_eff    = (l_emp <= cfg.eg_anchor_empties)
                        ? 64u : static_cast<uint8_t>(std::clamp(cfg.pv_leaf_depth, 1, 63));
                    ls.lambda_q8    = 255u;
                    ls.gen_id       = cfg.gen_id;
                    ls.pair_salt    = 0u;
                    out_singles.push_back(ls);
                    ++worker_stats.leaf_samples;
                    ++pv_leaves_recorded;
                };
                if (dres.has_pv1_leaf) {
                    record_pv_leaf(dres.pv1_leaf);
                }
                if (dres.has_pv2 && pv_leaves_recorded < cfg.pv_leaves_per_game &&
                    (64 - bb::popcount(dres.pv2_leaf.P | dres.pv2_leaf.O)) > 12) {
                    record_pv_leaf(dres.pv2_leaf);
                }
            } else {
                const bool collect_ts = (ts_col_ptr != nullptr && cfg.ts_per_move > 0 && ts_recorded < cfg.ts_max_per_game);
                if (collect_ts) {
                    ts_col_ptr->min_depth    = cfg.ts_min_depth;
                    ts_col_ptr->max_per_move = static_cast<size_t>(cfg.ts_per_move);
                }
                const auto res = champ_engine.search(
                    b.P, b.O, std::clamp(ply, 0, 59), active_cfg,
                    collect_ts ? ts_col_ptr : nullptr);
                worker_stats.total_nodes += res.nodes;
                root_score = res.score;
                best_sq    = res.best_move;
                used_depth = (res.completed_depth > 0) ? res.completed_depth : active_cfg.max_depth;

                if (collect_ts && !ts_col_ptr->samples.empty()) {
                    for (const auto& nd : ts_col_ptr->samples) {
                        if (ts_recorded >= cfg.ts_max_per_game) break;
                        if (static_cast<int>(nd.ply) < cfg.min_record_ply || nd.ply > 44) continue;
                        const bool lb = (nd.flags & FLAG_BOUND_LOWER) != 0;
                        const bool ub = (nd.flags & FLAG_BOUND_UPPER) != 0;
                        const bool is_exact = lb && ub;
                        const bool is_lo    = lb && !ub;
                        const bool is_hi    = !lb && ub;
                        if (!is_exact && !is_lo && !is_hi) continue;
                        const int raw_st = local_ev.evaluate_stateless_fast(
                            nd.P, nd.O, static_cast<int>(nd.ply)).score;
                        if (is_lo && !(raw_st + 96 < nd.search_score)) continue;
                        if (is_hi && !(raw_st - 96 > nd.search_score)) continue;
                        if (is_exact && !(std::abs(raw_st - nd.search_score) >= 128)) continue;

                        Sample32 tss{};
                        tss.P            = nd.P;
                        tss.O            = nd.O;
                        tss.leaf_val_q8  = score128_to_q8(nd.search_score);
                        tss.td_anchor_q8 = tss.leaf_val_q8;
                        tss.root_q_q8    = 0;
                        tss.weight_q8    = 128u;
                        tss.ply          = nd.ply;
                        tss.flags        = S32_OFFPOLICY_TRUNC;
                        tss.depth_eff    = nd.search_depth;
                        tss.lambda_q8    = is_exact ? S32_LAM_TS_EXACT
                                                    : (is_lo ? S32_LAM_TS_LOWER : S32_LAM_TS_UPPER);
                        tss.gen_id       = cfg.gen_id;
                        tss.pair_salt    = 0u;
                        out_singles.push_back(tss);
                        ++worker_stats.ts_samples;
                        ++ts_recorded;
                    }
                    ts_col_ptr->clear_move();
                }
            }

            if (from_prb && !has_prb_start_score) {
                prb_start_score128 = (stm_is_black == prb_start_stm) ? root_score : -root_score;
                has_prb_start_score = true;
            }

            if (cfg.early_abort_diff > 0 && std::abs(root_score) >= cfg.early_abort_diff * SCORE_UNIT) {
                ++consec_lopsided;
                if (consec_lopsided >= 2) {
                    early_aborted = true;
                    break;
                }
            } else {
                consec_lopsided = 0;
            }

            // Accumulate tactical ForkQueue positions on balanced midgame turns (skip unconditional push in RGSC)
            if (!is_fork && fork_queue != nullptr &&
                (!cfg.use_rgsc || fork_queue->size() < 64u) &&
                ply >= 14 && ply <= 36 &&
                std::abs(root_score) <= 6 * SCORE_UNIT) {
                fork_queue->push(b.P, b.O, ply, stm_is_black);
            }

            if (best_sq < 0 || best_sq >= 64 || !((moves >> best_sq) & 1ULL)) {
                best_sq = bb::ctz(moves);
            }
            int chosen_sq = best_sq;

            const bool check_dev  = want_deviate && !deviated && ply >= deviate_ply && ply <= 38;
            const bool check_pair = (cfg.pair_prob > 0.0f) &&
                                    (ply >= cfg.min_record_ply) &&
                                    (std::abs(root_score) <= 12 * SCORE_UNIT) &&
                                    (rng.next_unit() < static_cast<double>(cfg.pair_prob));

            bool did_big_deviate = false;
            if ((check_dev || check_pair) && (moves & ~(1ULL << best_sq)) != 0ULL) {
                // Symmetric-depth narrow-window 2nd-best probe
                const int probe_depth = std::max(6, used_depth - 2);
                const int alpha_floor = root_score - 7 * SCORE_UNIT;
                int sq2 = MOVE_NONE;
                int sc2 = -SCORE_INF;
                if (champ_engine.find_second_best_move(
                        b.P, b.O, std::clamp(ply, 0, 59), best_sq, root_score,
                        probe_depth, cfg.d_mid_mpc_t, active_cfg, sq2, sc2,
                        worker_stats.total_nodes, alpha_floor)) {
                    const int gap = root_score - sc2;
                    if (check_dev && gap <= cfg.deviate_max_gap_disc * SCORE_UNIT) {
                        chosen_sq = sq2;
                        deviated = true;
                        // Soft deviation: gaps <= 1.5 discs (192) do not truncate prior final-diff targets
                        did_big_deviate = (gap > 192);
                    }
                    if (ply >= cfg.min_record_ply &&
                        std::abs(root_score) <= 12 * SCORE_UNIT &&
                        gap >= 1 * SCORE_UNIT && gap <= 6 * SCORE_UNIT &&
                        ply + 1 <= 59) {
                        const uint64_t fl1 = bb::calc_flip(b.P, b.O, best_sq);
                        const uint64_t fl2 = bb::calc_flip(b.P, b.O, sq2);
                        const Board c1 = apply_move(b, best_sq, fl1);
                        const Board c2 = apply_move(b, sq2, fl2);
                        const int c1_score = std::clamp(-root_score, -SCORE_MAX, SCORE_MAX);
                        const int c2_score = std::clamp(-sc2, -SCORE_MAX, SCORE_MAX);
                        const int r1_score = std::clamp(root_score, -SCORE_MAX, SCORE_MAX);
                        const int r2_score = std::clamp(sc2, -SCORE_MAX, SCORE_MAX);
                        const int16_t rq1 = score128_to_q8(r1_score);
                        const int16_t rq2 = score128_to_q8(r2_score);
                        if (std::abs(static_cast<int>(rq1) - static_cast<int>(rq2)) >= 256) {
                            Sample32 s1{};
                            s1.P            = c1.P;
                            s1.O            = c1.O;
                            s1.leaf_val_q8  = score128_to_q8(c1_score);
                            s1.td_anchor_q8 = s1.leaf_val_q8;
                            s1.root_q_q8    = rq1;
                            s1.weight_q8    = 256u;
                            s1.ply          = static_cast<uint8_t>(ply + 1);
                            s1.flags        = S32_ROOT_SIGN_NEG;
                            s1.depth_eff    = static_cast<uint8_t>(std::clamp(used_depth - 1, 1, 63));
                            s1.lambda_q8    = 255u;
                            s1.gen_id       = cfg.gen_id;
                            s1.pair_salt    = 1u;

                            Sample32 s2{};
                            s2.P            = c2.P;
                            s2.O            = c2.O;
                            s2.leaf_val_q8  = score128_to_q8(c2_score);
                            s2.td_anchor_q8 = s2.leaf_val_q8;
                            s2.root_q_q8    = rq2;
                            s2.weight_q8    = 256u;
                            s2.ply          = static_cast<uint8_t>(ply + 1);
                            s2.flags        = static_cast<uint8_t>(S32_ROOT_SIGN_NEG | S32_PAIR_SECOND);
                            s2.depth_eff    = static_cast<uint8_t>(std::clamp(probe_depth, 1, 63));
                            s2.lambda_q8    = 255u;
                            s2.gen_id       = cfg.gen_id;
                            s2.pair_salt    = 1u;

                            out_pairs.emplace_back(s1, s2);
                            ++worker_stats.pair_count;
                        }
                    }
                }
            }

            // Midgame 1-ply OOD branch (d=8, MPC t=1.80, no S32_IS_LEAF_RESEARCH)
            if (cfg.ood_leaves_per_game > 0 && ood_recorded < cfg.ood_leaves_per_game &&
                ply >= 16 && ply <= 38 && bb::popcount(moves) >= 3) {
                const int rem_slots = std::max(1, (39 - ply) / 2);
                const double p_ood = std::min(1.0,
                    static_cast<double>(cfg.ood_leaves_per_game - ood_recorded) /
                    static_cast<double>(rem_slots));
                const uint64_t alt_moves = moves & ~(1ULL << best_sq);
                if (alt_moves != 0ULL && rng.next_unit() < p_ood) {
                    const int alt_sq = pick_random_legal_sq(alt_moves, rng);
                    const uint64_t alt_fl = bb::calc_flip(b.P, b.O, alt_sq);
                    Board ood_b = apply_move(b, alt_sq, alt_fl);
                    const int ood_ply = std::clamp(ply + 1, 0, 59);
                    bool ood_ok = true;
                    if (bb::get_moves(ood_b.P, ood_b.O) == 0ULL) {
                        if (bb::get_moves(ood_b.O, ood_b.P) == 0ULL) {
                            ood_ok = false;
                        } else {
                            ood_b = apply_pass(ood_b);
                        }
                    }
                    if (ood_ok && ood_ply >= cfg.min_record_ply) {
                        const int ood_sc = champ_engine.eval_leaf_depth_mpcoff(
                            ood_b.P, ood_b.O, ood_ply, cfg.mid_ood_depth, cfg.eg_anchor_empties,
                            worker_stats.total_nodes, cfg.mid_ood_mpc_t);
                        const int ood_emp = ood_b.empties();
                        Sample32 os{};
                        os.P            = ood_b.P;
                        os.O            = ood_b.O;
                        os.leaf_val_q8  = score128_to_q8(ood_sc);
                        os.td_anchor_q8 = os.leaf_val_q8;
                        os.root_q_q8    = os.leaf_val_q8;
                        os.weight_q8    = 256u;
                        os.ply          = static_cast<uint8_t>(ood_ply);
                        // No S32_IS_LEAF_RESEARCH: avoids 0.15x d4-leaf decay in trainer
                        os.flags        = static_cast<uint8_t>(S32_OFFPOLICY_TRUNC | S32_IS_FORK);
                        os.depth_eff    = (ood_emp <= cfg.eg_anchor_empties)
                            ? 64u : static_cast<uint8_t>(std::clamp(cfg.mid_ood_depth, 1, 63));
                        os.lambda_q8    = 255u;
                        os.gen_id       = cfg.gen_id;
                        os.pair_salt    = 0u;
                        out_singles.push_back(os);
                        ++worker_stats.ood_leaf_samples;
                        ++ood_recorded;
                    }
                }
            }

            DcrTraceEntry te{};
            te.P               = b.P;
            te.O               = b.O;
            te.ply             = static_cast<uint8_t>(std::clamp(ply, 0, 59));
            te.stm_is_black    = stm_is_black;
            te.is_deep         = true;
            te.offpolicy_after = did_big_deviate;
            te.deep_score128   = std::clamp(root_score, -SCORE_MAX, SCORE_MAX);
            te.depth_eff       = static_cast<uint8_t>(std::clamp(used_depth, 1, 63));
            te.flags           = is_fork ? S32_IS_FORK : S32_NONE;
            te.lambda_q8       = dcr_root_lambda_q8(ply);
            te.weight_q8       = (!is_fork && ply < n_rand + 4) ? 320u : 256u;
            trace.push_back(te);

            const uint64_t fl = bb::calc_flip(b.P, b.O, chosen_sq);
            b = apply_move(b, chosen_sq, fl);
            stm_is_black = !stm_is_black;
            ++ply;
        }
    } else if (cfg.clean_v5) {
        const bool want_deviate = (cfg.deviate_prob > 0.0f) &&
                                  (rng.next_unit() < static_cast<double>(cfg.deviate_prob));
        const int dev_lo = std::max(12, n_rand);
        const int dev_hi = 38;
        const int deviate_ply = (dev_lo <= dev_hi)
            ? (dev_lo + static_cast<int>(rng.next() % static_cast<uint64_t>(dev_hi - dev_lo + 1)))
            : (dev_hi + 1);
        bool deviated = false;
        int consec_lopsided = 0;

        // Wide-Diversity Clean Self-Play v5 Midgame phase (empties > cfg.eg_anchor_empties)
        while (consec_pass < 2) {
            const int empties = b.empties();
            if (empties == 0 || empties <= cfg.eg_anchor_empties) break;

            const uint64_t moves = bb::get_moves(b.P, b.O);
            if (moves == 0ULL) {
                if (bb::get_moves(b.O, b.P) == 0ULL) {
                    consec_pass = 2;
                    break;
                }
                b = apply_pass(b);
                stm_is_black = !stm_is_black;
                ++consec_pass;
                continue;
            }
            consec_pass = 0;

            const bool use_deep = (cfg.p_deep > 0.0f) && (rng.next_unit() < static_cast<double>(cfg.p_deep));
            const auto& active_cfg = use_deep ? deep_cfg : mid_cfg;
            const auto res = champ_engine.search(b.P, b.O, std::clamp(ply, 0, 59), active_cfg);
            worker_stats.total_nodes += res.nodes;

            if (cfg.early_abort_diff > 0 && std::abs(res.score) >= cfg.early_abort_diff * SCORE_UNIT) {
                ++consec_lopsided;
                if (consec_lopsided >= 2) {
                    early_aborted = true;
                    break;
                }
            } else {
                consec_lopsided = 0;
            }

            int best_sq = res.best_move;
            if (best_sq < 0 || best_sq >= 64 || !((moves >> best_sq) & 1ULL)) {
                best_sq = bb::ctz(moves);
            }
            int chosen_sq = best_sq;
            const int used_depth = (res.completed_depth > 0) ? res.completed_depth : active_cfg.max_depth;

            const bool check_dev = want_deviate && !deviated && ply >= deviate_ply && ply <= 38;
            const bool check_pair = (cfg.pair_prob > 0.0f) &&
                                    (ply >= cfg.min_record_ply) &&
                                    (std::abs(res.score) <= 12 * SCORE_UNIT) &&
                                    (rng.next_unit() < static_cast<double>(cfg.pair_prob));

            bool did_deviate = false;
            if ((check_dev || check_pair) && (moves & ~(1ULL << best_sq)) != 0ULL) {
                const int probe_depth = std::max(4, used_depth - 4);
                int sq2 = MOVE_NONE;
                int sc2 = -SCORE_INF;
                if (champ_engine.find_second_best_move(
                        b.P, b.O, std::clamp(ply, 0, 59), best_sq, res.score,
                        probe_depth, 1.65f, active_cfg, sq2, sc2, worker_stats.total_nodes)) {
                    const int gap = res.score - sc2;
                    if (check_dev && gap <= cfg.deviate_max_gap_disc * SCORE_UNIT) {
                        chosen_sq = sq2;
                        deviated = true;
                        did_deviate = true;
                    }
                    if (ply >= cfg.min_record_ply &&
                        std::abs(res.score) <= 12 * SCORE_UNIT &&
                        gap >= 1 * SCORE_UNIT && gap <= 6 * SCORE_UNIT &&
                        ply + 1 <= 59) {
                        const uint64_t fl1 = bb::calc_flip(b.P, b.O, best_sq);
                        const uint64_t fl2 = bb::calc_flip(b.P, b.O, sq2);
                        const Board c1 = apply_move(b, best_sq, fl1);
                        const Board c2 = apply_move(b, sq2, fl2);
                        const int c1_score = std::clamp(-res.score, -SCORE_MAX, SCORE_MAX);
                        const int c2_score = std::clamp(-sc2, -SCORE_MAX, SCORE_MAX);
                        const int r1_score = std::clamp(res.score, -SCORE_MAX, SCORE_MAX);
                        const int r2_score = std::clamp(sc2, -SCORE_MAX, SCORE_MAX);
                        const int16_t rq1 = score128_to_q8(r1_score);
                        const int16_t rq2 = score128_to_q8(r2_score);
                        if (std::abs(static_cast<int>(rq1) - static_cast<int>(rq2)) >= 256) {
                            Sample32 s1{};
                            s1.P            = c1.P;
                            s1.O            = c1.O;
                            s1.leaf_val_q8  = score128_to_q8(c1_score);
                            s1.td_anchor_q8 = s1.leaf_val_q8;
                            s1.root_q_q8    = rq1;
                            s1.weight_q8    = 256u;
                            s1.ply          = static_cast<uint8_t>(ply + 1);
                            s1.flags        = S32_ROOT_SIGN_NEG;
                            s1.depth_eff    = static_cast<uint8_t>(std::clamp(used_depth - 1, 1, 63));
                            s1.lambda_q8    = 255u;
                            s1.gen_id       = cfg.gen_id;
                            s1.pair_salt    = 1u;

                            Sample32 s2{};
                            s2.P            = c2.P;
                            s2.O            = c2.O;
                            s2.leaf_val_q8  = score128_to_q8(c2_score);
                            s2.td_anchor_q8 = s2.leaf_val_q8;
                            s2.root_q_q8    = rq2;
                            s2.weight_q8    = 256u;
                            s2.ply          = static_cast<uint8_t>(ply + 1);
                            s2.flags        = static_cast<uint8_t>(S32_ROOT_SIGN_NEG | S32_PAIR_SECOND);
                            s2.depth_eff    = static_cast<uint8_t>(std::clamp(probe_depth, 1, 63));
                            s2.lambda_q8    = 255u;
                            s2.gen_id       = cfg.gen_id;
                            s2.pair_salt    = 1u;

                            out_pairs.emplace_back(s1, s2);
                            ++worker_stats.pair_count;
                        }
                    }
                }
            }

            DcrTraceEntry te{};
            te.P               = b.P;
            te.O               = b.O;
            te.ply             = static_cast<uint8_t>(std::clamp(ply, 0, 59));
            te.stm_is_black    = stm_is_black;
            te.is_deep         = true;
            te.offpolicy_after = did_deviate;
            te.deep_score128   = std::clamp(res.score, -SCORE_MAX, SCORE_MAX);
            te.depth_eff       = static_cast<uint8_t>(std::clamp(used_depth, 1, 63));
            te.flags           = S32_NONE;
            te.lambda_q8       = dcr_root_lambda_q8(ply);
            te.weight_q8       = (ply < n_rand + 4) ? 320u : 256u;
            trace.push_back(te);

            const uint64_t fl = bb::calc_flip(b.P, b.O, chosen_sq);
            b = apply_move(b, chosen_sq, fl);
            stm_is_black = !stm_is_black;
            ++ply;
        }
    } else if (cfg.clean_v4) {
        const bool want_deviate = (cfg.deviate_prob > 0.0f) &&
                                  (rng.next_unit() < static_cast<double>(cfg.deviate_prob));
        const int deviate_ply = 12 + static_cast<int>(rng.next() % 23ULL); // U[12, 34]
        bool deviated = false;
        int consec_lopsided = 0;

        // Clean Self-Play v4 Midgame phase (empties > cfg.eg_anchor_empties)
        while (consec_pass < 2) {
            const int empties = b.empties();
            if (empties == 0 || empties <= cfg.eg_anchor_empties) break;

            const uint64_t moves = bb::get_moves(b.P, b.O);
            if (moves == 0ULL) {
                if (bb::get_moves(b.O, b.P) == 0ULL) {
                    consec_pass = 2;
                    break;
                }
                b = apply_pass(b);
                stm_is_black = !stm_is_black;
                ++consec_pass;
                continue;
            }
            consec_pass = 0;

            const bool use_deep = (cfg.p_deep > 0.0f) && (rng.next_unit() < static_cast<double>(cfg.p_deep));
            const auto& active_cfg = use_deep ? deep_cfg : mid_cfg;
            const auto res = champ_engine.search(b.P, b.O, std::clamp(ply, 0, 59), active_cfg);
            worker_stats.total_nodes += res.nodes;

            if (cfg.early_abort_diff > 0 && std::abs(res.score) >= cfg.early_abort_diff * SCORE_UNIT) {
                ++consec_lopsided;
                if (consec_lopsided >= 2) {
                    early_aborted = true;
                    break;
                }
            } else {
                consec_lopsided = 0;
            }

            int best_sq = res.best_move;
            if (best_sq < 0 || best_sq >= 64 || !((moves >> best_sq) & 1ULL)) {
                best_sq = bb::ctz(moves);
            }
            int chosen_sq = best_sq;
            const int used_depth = (res.completed_depth > 0) ? res.completed_depth : active_cfg.max_depth;

            const bool check_dev = want_deviate && !deviated && ply >= deviate_ply && ply <= 34;
            const bool check_pair = (cfg.pair_prob > 0.0f) &&
                                    (std::abs(res.score) <= 12 * SCORE_UNIT) &&
                                    (rng.next_unit() < static_cast<double>(cfg.pair_prob));

            bool did_deviate = false;
            if ((check_dev || check_pair) && (moves & ~(1ULL << best_sq)) != 0ULL) {
                const int probe_depth = std::max(4, used_depth - 4);
                int sq2 = MOVE_NONE;
                int sc2 = -SCORE_INF;
                if (champ_engine.find_second_best_move(
                        b.P, b.O, std::clamp(ply, 0, 59), best_sq, res.score,
                        probe_depth, 1.65f, active_cfg, sq2, sc2, worker_stats.total_nodes)) {
                    const int gap = res.score - sc2;
                    if (check_dev && gap <= cfg.deviate_max_gap_disc * SCORE_UNIT) {
                        chosen_sq = sq2;
                        deviated = true;
                        did_deviate = true;
                    }
                    if (std::abs(res.score) <= 12 * SCORE_UNIT &&
                        gap >= 1 * SCORE_UNIT && gap <= 6 * SCORE_UNIT &&
                        ply + 1 <= 59) {
                        const uint64_t fl1 = bb::calc_flip(b.P, b.O, best_sq);
                        const uint64_t fl2 = bb::calc_flip(b.P, b.O, sq2);
                        const Board c1 = apply_move(b, best_sq, fl1);
                        const Board c2 = apply_move(b, sq2, fl2);
                        const int c1_score = std::clamp(-res.score, -SCORE_MAX, SCORE_MAX);
                        const int c2_score = std::clamp(-sc2, -SCORE_MAX, SCORE_MAX);
                        const int r1_score = std::clamp(res.score, -SCORE_MAX, SCORE_MAX);
                        const int r2_score = std::clamp(sc2, -SCORE_MAX, SCORE_MAX);
                        const int16_t rq1 = score128_to_q8(r1_score);
                        const int16_t rq2 = score128_to_q8(r2_score);
                        if (std::abs(static_cast<int>(rq1) - static_cast<int>(rq2)) >= 256) {
                            Sample32 s1{};
                            s1.P            = c1.P;
                            s1.O            = c1.O;
                            s1.leaf_val_q8  = score128_to_q8(c1_score);
                            s1.td_anchor_q8 = s1.leaf_val_q8;
                            s1.root_q_q8    = rq1;
                            s1.weight_q8    = 256u;
                            s1.ply          = static_cast<uint8_t>(ply + 1);
                            s1.flags        = S32_ROOT_SIGN_NEG;
                            s1.depth_eff    = static_cast<uint8_t>(std::clamp(used_depth - 1, 1, 63));
                            s1.lambda_q8    = 255u;
                            s1.gen_id       = cfg.gen_id;
                            s1.pair_salt    = 1u;

                            Sample32 s2{};
                            s2.P            = c2.P;
                            s2.O            = c2.O;
                            s2.leaf_val_q8  = score128_to_q8(c2_score);
                            s2.td_anchor_q8 = s2.leaf_val_q8;
                            s2.root_q_q8    = rq2;
                            s2.weight_q8    = 256u;
                            s2.ply          = static_cast<uint8_t>(ply + 1);
                            s2.flags        = static_cast<uint8_t>(S32_ROOT_SIGN_NEG | S32_PAIR_SECOND);
                            s2.depth_eff    = static_cast<uint8_t>(std::clamp(probe_depth, 1, 63));
                            s2.lambda_q8    = 255u;
                            s2.gen_id       = cfg.gen_id;
                            s2.pair_salt    = 1u;

                            out_pairs.emplace_back(s1, s2);
                            ++worker_stats.pair_count;
                        }
                    }
                }
            }

            DcrTraceEntry te{};
            te.P               = b.P;
            te.O               = b.O;
            te.ply             = static_cast<uint8_t>(std::clamp(ply, 0, 59));
            te.stm_is_black    = stm_is_black;
            te.is_deep         = true;
            te.offpolicy_after = did_deviate;
            te.deep_score128   = std::clamp(res.score, -SCORE_MAX, SCORE_MAX);
            te.depth_eff       = static_cast<uint8_t>(std::clamp(used_depth, 1, 63));
            te.flags           = S32_NONE;
            te.lambda_q8       = dcr_root_lambda_q8(ply);
            te.weight_q8       = 256u;
            trace.push_back(te);

            const uint64_t fl = bb::calc_flip(b.P, b.O, chosen_sq);
            b = apply_move(b, chosen_sq, fl);
            stm_is_black = !stm_is_black;
            ++ply;
        }
    } else if (cfg.clean_v3) {
        const int deviate_ply = 12 + static_cast<int>(rng.next() % 23ULL); // U[12, 34]
        bool deviated = false;
        int consec_lopsided = 0;

        // Clean Self-Play v3 Midgame phase (empties > cfg.eg_anchor_empties)
        while (consec_pass < 2) {
            const int empties = b.empties();
            if (empties == 0 || empties <= cfg.eg_anchor_empties) break;

            const uint64_t moves = bb::get_moves(b.P, b.O);
            if (moves == 0ULL) {
                if (bb::get_moves(b.O, b.P) == 0ULL) {
                    consec_pass = 2;
                    break;
                }
                b = apply_pass(b);
                stm_is_black = !stm_is_black;
                ++consec_pass;
                continue;
            }
            consec_pass = 0;

            const bool use_deep = (cfg.p_deep > 0.0f) && (rng.next_unit() < static_cast<double>(cfg.p_deep));
            const auto& active_cfg = use_deep ? deep_cfg : mid_cfg;
            const auto res = champ_engine.search(b.P, b.O, std::clamp(ply, 0, 59), active_cfg);
            worker_stats.total_nodes += res.nodes;

            if (cfg.early_abort_diff > 0 && std::abs(res.score) >= cfg.early_abort_diff * SCORE_UNIT) {
                ++consec_lopsided;
                if (consec_lopsided >= 2) {
                    early_aborted = true;
                    break;
                }
            } else {
                consec_lopsided = 0;
            }

            int chosen_sq = res.best_move;
            if (chosen_sq < 0 || chosen_sq >= 64 || !((moves >> chosen_sq) & 1ULL)) {
                chosen_sq = bb::ctz(moves);
            }

            bool did_deviate = false;
            if (!deviated && ply >= deviate_ply && ply <= 34) {
                const uint64_t alt_moves = moves & ~(1ULL << chosen_sq);
                if (alt_moves != 0ULL) {
                    chosen_sq = pick_random_legal_sq(alt_moves, rng);
                    deviated = true;
                    did_deviate = true;
                }
            }

            const int used_depth = (res.completed_depth > 0) ? res.completed_depth : active_cfg.max_depth;
            DcrTraceEntry te{};
            te.P               = b.P;
            te.O               = b.O;
            te.ply             = static_cast<uint8_t>(std::clamp(ply, 0, 59));
            te.stm_is_black    = stm_is_black;
            te.is_deep         = true;
            te.offpolicy_after = did_deviate;
            te.deep_score128   = std::clamp(res.score, -SCORE_MAX, SCORE_MAX);
            te.depth_eff       = static_cast<uint8_t>(std::clamp(used_depth, 1, 63));
            te.flags           = S32_NONE;
            te.lambda_q8       = dcr_root_lambda_q8(ply);
            te.weight_q8       = 256u;
            trace.push_back(te);

            const uint64_t fl = bb::calc_flip(b.P, b.O, chosen_sq);
            b = apply_move(b, chosen_sq, fl);
            stm_is_black = !stm_is_black;
            ++ply;
        }
    } else
    // Midgame phase (empties > cfg.eg_anchor_empties)
    while (consec_pass < 2) {
        const int empties = b.empties();
        if (empties == 0 || empties <= cfg.eg_anchor_empties) break;

        const uint64_t moves = bb::get_moves(b.P, b.O);
        if (moves == 0ULL) {
            if (bb::get_moves(b.O, b.P) == 0ULL) {
                consec_pass = 2;
                break;
            }
            b = apply_pass(b);
            stm_is_black = !stm_is_black;
            ++consec_pass;
            continue;
        }
        consec_pass = 0;

        const bool opp_turn = use_pool && (stm_is_black == pool_plays_black);
        if (opp_turn) {
            const auto res = opp_engine->search(b.P, b.O, std::clamp(ply, 0, 59), fast_cfg);
            worker_stats.total_nodes += res.nodes;

            DcrTraceEntry te{};
            te.P               = b.P;
            te.O               = b.O;
            te.ply             = static_cast<uint8_t>(std::clamp(ply, 0, 59));
            te.stm_is_black    = stm_is_black;
            te.is_deep         = false;
            te.offpolicy_after = true;
            trace.push_back(te);

            int chosen_sq = res.best_move;
            if (chosen_sq < 0 || chosen_sq >= 64 || !((moves >> chosen_sq) & 1ULL)) {
                chosen_sq = bb::ctz(moves);
            }
            const uint64_t fl = bb::calc_flip(b.P, b.O, chosen_sq);
            b = apply_move(b, chosen_sq, fl);
            stm_is_black = !stm_is_black;
            ++ply;
            continue;
        }

        const bool can_record = is_fork || (ply >= n_rand + 1);
        bool high_sigma = false;
        if constexpr (Eval::kHasSigma) {
            if (can_record) {
                const auto eo = local_ev.evaluate_stateless(b.P, b.O, std::clamp(ply, 0, 59));
                float thresh = cfg.sigma_p90_thresh;
                if (thresh <= 0.0f) {
                    const float mean_s = (mpc != nullptr) ? mpc->mean_leaf_sigma(ply / 10) : 900.0f;
                    thresh = mean_s * cfg.sigma_p90_mult;
                }
                high_sigma = (static_cast<float>(eo.sigma) > thresh);
            }
        }

        const double u_tier = rng.next_unit();
        const bool do_deep = can_record &&
                             ((u_tier < static_cast<double>(cfg.p_deep)) ||
                              (high_sigma && rng.next_unit() < 0.25));
        const bool do_mid  = can_record && !do_deep &&
                             (cfg.d_mid > cfg.d_fast && cfg.p_mid > 0.0f &&
                              u_tier < static_cast<double>(cfg.p_deep + cfg.p_mid));

        auto maybe_record_ood_leaf = [&](int main_sq) {
            const int num_mv = bb::popcount(moves);
            if (!can_record || cfg.ood_leaves_per_game <= 0 || ood_recorded >= cfg.ood_leaves_per_game ||
                empties < 22 || empties > 48 || num_mv < 3) {
                return;
            }
            const int rem_slots = std::max(1, (empties - 21) / 2);
            const double p_ood = std::min(1.0, static_cast<double>(cfg.ood_leaves_per_game - ood_recorded) /
                                               static_cast<double>(rem_slots));
            if (rng.next_unit() >= p_ood) return;

            const uint64_t alt_moves = moves & ~(1ULL << main_sq);
            if (alt_moves == 0ULL) return;
            const int ood_sq = pick_random_legal_sq(alt_moves, rng);
            const uint64_t ood_fl = bb::calc_flip(b.P, b.O, ood_sq);
            Board ood_b = apply_move(b, ood_sq, ood_fl);
            int ood_ply = ply + 1;
            if (bb::get_moves(ood_b.P, ood_b.O) == 0ULL) {
                if (bb::get_moves(ood_b.O, ood_b.P) == 0ULL) return;
                ood_b = apply_pass(ood_b);
            }
            const int l_sc = champ_engine.eval_leaf_d4_mpcoff(
                ood_b.P, ood_b.O, std::clamp(ood_ply, 0, 59), cfg.eg_anchor_empties, worker_stats.total_nodes
            );
            Sample32 os{};
            os.P            = ood_b.P;
            os.O            = ood_b.O;
            os.leaf_val_q8  = score128_to_q8(l_sc);
            os.td_anchor_q8 = os.leaf_val_q8;
            os.root_q_q8    = os.leaf_val_q8;
            os.weight_q8    = 256u;
            os.ply          = static_cast<uint8_t>(std::clamp(ood_ply, 0, 59));
            os.flags        = is_fork ? static_cast<uint8_t>(S32_IS_LEAF_RESEARCH | S32_IS_FORK)
                                      : static_cast<uint8_t>(S32_IS_LEAF_RESEARCH);
            os.depth_eff    = 4u;
            os.lambda_q8    = 255u;
            os.gen_id       = cfg.gen_id;
            os.pair_salt    = 0u;
            out_singles.push_back(os);
            ++worker_stats.ood_leaf_samples;
            ++ood_recorded;
        };

        if (do_deep || do_mid) {
            const auto& tier_cfg = do_deep ? deep_cfg : mid_cfg;
            const auto dres = champ_engine.search_root_dcr_with_leaves(
                b.P, b.O, std::clamp(ply, 0, 59), tier_cfg, cfg.leaf_research
            );
            worker_stats.total_nodes += dres.nodes;

            if (!is_fork && fork_queue != nullptr && ply >= 16 && ply <= 34 &&
                std::abs(dres.best_score) <= 6 * SCORE_UNIT) {
                fork_queue->push(b.P, b.O, ply, stm_is_black);
            }

            uint8_t rflags = S32_NONE;
            if (is_fork) rflags |= S32_IS_FORK;
            if (high_sigma) rflags |= S32_HIGH_SIGMA;

            DcrTraceEntry te{};
            te.P             = b.P;
            te.O             = b.O;
            te.ply           = static_cast<uint8_t>(std::clamp(ply, 0, 59));
            te.stm_is_black  = stm_is_black;
            te.is_deep       = true;
            te.deep_score128 = std::clamp(dres.best_score, -SCORE_MAX, SCORE_MAX);
            te.depth_eff     = static_cast<uint8_t>(std::clamp(dres.completed_depth, 0, 63));
            te.flags         = rflags;
            te.lambda_q8     = dcr_root_lambda_q8(ply);
            te.weight_q8     = 256u;
            trace.push_back(te);

            if (cfg.leaf_research && dres.has_pv1_leaf) {
                auto make_leaf_s32 = [&](const search::DcrLeafInfo& lf, int root_sc128) -> Sample32 {
                    const int l_sc = champ_engine.eval_leaf_d4_mpcoff(
                        lf.P, lf.O, lf.ply, cfg.eg_anchor_empties, worker_stats.total_nodes
                    );
                    const int l_emp = 64 - bb::popcount(lf.P | lf.O);
                    Sample32 ls{};
                    ls.P            = lf.P;
                    ls.O            = lf.O;
                    ls.leaf_val_q8  = score128_to_q8(l_sc);
                    ls.td_anchor_q8 = ls.leaf_val_q8;
                    ls.root_q_q8    = score128_to_q8(root_sc128);
                    ls.weight_q8    = 256u;
                    ls.ply          = static_cast<uint8_t>(std::clamp(lf.ply, 0, 59));
                    uint8_t lflags  = S32_IS_LEAF_RESEARCH;
                    if (lf.root_sign < 0) lflags |= S32_ROOT_SIGN_NEG;
                    if (is_fork) lflags |= S32_IS_FORK;
                    if (high_sigma) lflags |= S32_HIGH_SIGMA;
                    ls.flags        = lflags;
                    ls.depth_eff    = (l_emp <= cfg.eg_anchor_empties) ? 64u : 4u;
                    ls.lambda_q8    = 255u;
                    ls.gen_id       = cfg.gen_id;
                    ls.pair_salt    = 0u;
                    return ls;
                };

                Sample32 s_pv1 = make_leaf_s32(dres.pv1_leaf, dres.best_score);
                if (dres.has_pv2) {
                    Sample32 s_pv2 = make_leaf_s32(dres.pv2_leaf, dres.pv2_score);
                    out_pairs.emplace_back(s_pv1, s_pv2);
                    worker_stats.leaf_samples += 2ULL;
                    worker_stats.pair_count += 1ULL;
                } else {
                    out_singles.push_back(s_pv1);
                    worker_stats.leaf_samples += 1ULL;
                }
            }

            int chosen_sq = dres.best_move;
            if (chosen_sq < 0 || chosen_sq >= 64 || !((moves >> chosen_sq) & 1ULL)) {
                chosen_sq = bb::ctz(moves);
            }
            maybe_record_ood_leaf(chosen_sq);
            const uint64_t fl = bb::calc_flip(b.P, b.O, chosen_sq);
            b = apply_move(b, chosen_sq, fl);
            stm_is_black = !stm_is_black;
            ++ply;
            continue;
        }

        // Fast 75% turn (unrecorded, pass-through in TD trace)
        const auto fres = champ_engine.search(b.P, b.O, std::clamp(ply, 0, 59), fast_cfg);
        worker_stats.total_nodes += fres.nodes;

        DcrTraceEntry te{};
        te.P            = b.P;
        te.O            = b.O;
        te.ply          = static_cast<uint8_t>(std::clamp(ply, 0, 59));
        te.stm_is_black = stm_is_black;
        te.is_deep      = false;
        trace.push_back(te);

        int chosen_sq = fres.best_move;
        if (chosen_sq < 0 || chosen_sq >= 64 || !((moves >> chosen_sq) & 1ULL)) {
            chosen_sq = bb::ctz(moves);
        }
        const int num_moves = bb::popcount(moves);
        if (num_moves > 1 && cfg.fast_tie_margin > 0 && !fres.exact_endgame) {
            int candidates[MAX_MOVES];
            int ncand = 0;
            candidates[ncand++] = chosen_sq;
            const int threshold = fres.score - cfg.fast_tie_margin;
            uint64_t rem = moves & ~(1ULL << chosen_sq);
            while (rem) {
                const int sq = bb::ctz(rem);
                rem &= (rem - 1);
                if (champ_engine.prove_move_ge(b.P, b.O, sq, fast_cfg.max_depth, std::clamp(ply, 0, 59),
                                               threshold, fast_cfg, worker_stats.total_nodes)) {
                    candidates[ncand++] = sq;
                }
            }
            if (ncand > 1) {
                chosen_sq = candidates[static_cast<int>(rng.next() % static_cast<uint64_t>(ncand))];
            }
        }

        maybe_record_ood_leaf(chosen_sq);
        const uint64_t fl = bb::calc_flip(b.P, b.O, chosen_sq);
        b = apply_move(b, chosen_sq, fl);
        stm_is_black = !stm_is_black;
        ++ply;
    }

    // Exact endgame playout (empties <= cfg.eg_anchor_empties)
    const bool do_reuse_eg_tt = (cfg.reuse_eg_tt || cfg.clean_v3 || cfg.clean_v4 || cfg.clean_v5 || cfg.clean_v6);
    int eg_ood_recorded = 0;
    if (!early_aborted) {
        if (do_reuse_eg_tt) {
            tt_gen = static_cast<uint8_t>((tt_gen + 1) & 0x7F);
        }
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
                ++consec_pass;
                continue;
            }
            consec_pass = 0;

            int best_sq = MOVE_NONE;
            uint64_t eg_nodes = 0;
            if (!do_reuse_eg_tt) {
                tt_gen = static_cast<uint8_t>((tt_gen + 1) & 0x7F);
            }
            const int eg_diff = search::solve_endgame_nws(b.P, b.O, tt, tt_gen, best_sq, eg_nodes, 0, cfg.mo_eval.get(), true);
            worker_stats.total_nodes += eg_nodes;
            if (best_sq < 0 || best_sq >= 64 || !((moves >> best_sq) & 1ULL)) {
                best_sq = bb::ctz(moves);
            }

            if (!has_eg_anchor) {
                has_eg_anchor = true;
                eg_anchor_diff = static_cast<double>(eg_diff);
                eg_anchor_stm = stm_is_black;
            }

            const bool record_eg = (cfg.clean_v5 || cfg.clean_v6)
                ? true
                : (cfg.clean_v4
                       ? ((empties > 6) || ((rng.next() & 1ULL) == 0ULL))
                       : ((!cfg.clean_v3) || (empties > 6) || ((rng.next() & 3ULL) == 0ULL)));
            if (record_eg && ply >= cfg.min_record_ply) {
                Sample32 es{};
                es.P            = b.P;
                es.O            = b.O;
                es.leaf_val_q8  = discs_to_q8(static_cast<double>(eg_diff));
                es.td_anchor_q8 = es.leaf_val_q8;
                es.root_q_q8    = 0;
                es.weight_q8    = 256u;
                es.ply          = static_cast<uint8_t>(std::clamp(ply, 0, 59));
                es.flags        = is_fork ? static_cast<uint8_t>(S32_ENDGAME_EXACT | S32_IS_FORK) : static_cast<uint8_t>(S32_ENDGAME_EXACT);
                es.depth_eff    = 64u;
                es.lambda_q8    = 0u;
                es.gen_id       = cfg.gen_id;
                es.pair_salt    = 0u;
                out_singles.push_back(es);
                exact_onpolicy_slots.emplace_back(out_singles.size() - 1u, stm_is_black);
                ++worker_stats.exact_samples;
            }

            const bool eg_ood_match = cfg.clean_v6
                ? (eg_ood_recorded < 2 &&
                   (empties == 17 || empties == 16 || empties == 15 || empties == 13 ||
                    empties == 12 || empties == 11 || empties == 9  || empties == 8))
                : (empties == 16 || empties == 12 || empties == 8);
            if ((cfg.eg_ood_probe || cfg.clean_v5 || cfg.clean_v6) &&
                eg_ood_match &&
                cfg.eg_ood_prob > 0.0f) {
                const uint64_t alt_moves = moves & ~(1ULL << best_sq);
                if (alt_moves != 0ULL && rng.next_unit() < static_cast<double>(cfg.eg_ood_prob)) {
                    const int alt_sq = pick_random_legal_sq(alt_moves, rng);
                    const uint64_t alt_fl = bb::calc_flip(b.P, b.O, alt_sq);
                    const Board alt_c = apply_move(b, alt_sq, alt_fl);
                    int alt_child_diff = 0;
                    if (alt_c.P == 0ULL) {
                        alt_child_diff = -64;
                    } else {
                        int dummy_sq = MOVE_NONE;
                        uint64_t ood_nodes = 0ULL;
                        alt_child_diff = search::solve_endgame_nws(
                            alt_c.P, alt_c.O, tt, tt_gen, dummy_sq, ood_nodes, 0, cfg.mo_eval.get(), true);
                        worker_stats.total_nodes += ood_nodes;
                    }
                    const int child_ply = std::clamp(ply + 1, 0, 59);
                    if (child_ply >= cfg.min_record_ply) {
                        Sample32 os{};
                        os.P            = alt_c.P;
                        os.O            = alt_c.O;
                        os.leaf_val_q8  = discs_to_q8(static_cast<double>(alt_child_diff));
                        os.td_anchor_q8 = os.leaf_val_q8;
                        os.root_q_q8    = 0;
                        os.weight_q8    = 256u;
                        os.ply          = static_cast<uint8_t>(child_ply);
                        os.flags        = static_cast<uint8_t>(S32_ENDGAME_EXACT | S32_IS_FORK);
                        os.depth_eff    = 64u;
                        os.lambda_q8    = 0u;
                        os.gen_id       = cfg.gen_id;
                        os.pair_salt    = 0u;
                        out_singles.push_back(os);
                        ++worker_stats.eg_ood_samples;
                        ++eg_ood_recorded;

                        const int gap = eg_diff - (-alt_child_diff);
                        if (gap >= 1 && gap <= 8 && std::abs(eg_diff) <= 16 && ply + 1 <= 59) {
                            const uint64_t fl_best = bb::calc_flip(b.P, b.O, best_sq);
                            const Board best_c = apply_move(b, best_sq, fl_best);
                            const int16_t rq1 = discs_to_q8(static_cast<double>(eg_diff));
                            const int16_t rq2 = discs_to_q8(static_cast<double>(-alt_child_diff));
                            if (std::abs(static_cast<int>(rq1) - static_cast<int>(rq2)) >= 256) {
                                Sample32 s1{};
                                s1.P            = best_c.P;
                                s1.O            = best_c.O;
                                s1.leaf_val_q8  = discs_to_q8(static_cast<double>(-eg_diff));
                                s1.td_anchor_q8 = s1.leaf_val_q8;
                                s1.root_q_q8    = rq1;
                                s1.weight_q8    = 256u;
                                s1.ply          = static_cast<uint8_t>(ply + 1);
                                s1.flags        = static_cast<uint8_t>(S32_ROOT_SIGN_NEG | S32_ENDGAME_EXACT);
                                s1.depth_eff    = 64u;
                                s1.lambda_q8    = 0u;
                                s1.gen_id       = cfg.gen_id;
                                s1.pair_salt    = 1u;

                                Sample32 s2{};
                                s2.P            = alt_c.P;
                                s2.O            = alt_c.O;
                                s2.leaf_val_q8  = discs_to_q8(static_cast<double>(alt_child_diff));
                                s2.td_anchor_q8 = s2.leaf_val_q8;
                                s2.root_q_q8    = rq2;
                                s2.weight_q8    = 256u;
                                s2.ply          = static_cast<uint8_t>(ply + 1);
                                s2.flags        = static_cast<uint8_t>(S32_ROOT_SIGN_NEG | S32_ENDGAME_EXACT | S32_PAIR_SECOND);
                                s2.depth_eff    = 64u;
                                s2.lambda_q8    = 0u;
                                s2.gen_id       = cfg.gen_id;
                                s2.pair_salt    = 1u;

                                out_pairs.emplace_back(s1, s2);
                                ++worker_stats.pair_count;
                            }
                        }
                    }
                }
            }

            const uint64_t fl = bb::calc_flip(b.P, b.O, best_sq);
            b = apply_move(b, best_sq, fl);
            stm_is_black = !stm_is_black;
            ++ply;
        }
    }

    if (!has_eg_anchor) {
        eg_anchor_diff = static_cast<double>(final_disc_diff(b.P, b.O));
        eg_anchor_stm = stm_is_black;
    }

    if (cfg.raw_td_target || cfg.clean_v3 || cfg.clean_v4 || cfg.clean_v5 || cfg.clean_v6) {
        backfill_dcr_raw_final(trace, eg_anchor_diff, eg_anchor_stm, early_aborted);
    } else {
        backfill_dcr_td_lambda(trace, eg_anchor_diff, eg_anchor_stm, static_cast<double>(cfg.td_lambda));
    }

    out_single_owns.assign(out_singles.size(), Ownership16{});
    const bool has_terminal = !early_aborted && ((b.P | b.O) != 0ULL) && ((b.P & b.O) == 0ULL);
    const uint64_t term_B = stm_is_black ? b.P : b.O;
    const uint64_t term_W = stm_is_black ? b.O : b.P;
    if (cfg.record_ownership && has_terminal) {
        for (const auto& slot : exact_onpolicy_slots) {
            out_single_owns[slot.first] = slot.second
                ? Ownership16{term_B, term_W}
                : Ownership16{term_W, term_B};
            ++worker_stats.own_samples;
        }
    }

    if (!early_aborted && use_pool && cfg.use_pfsp && pfsp != nullptr) {
        const double champ_diff = static_cast<double>(
            (pool_plays_black == eg_anchor_stm) ? -eg_anchor_diff : eg_anchor_diff);
        pfsp->record_result(pool_idx, champ_diff);
    }

    if (cfg.use_rgsc && fork_queue != nullptr && !early_aborted) {
        if (from_prb && has_prb_start_score && !use_pool) {
            const float s_fin = static_cast<float>(
                (prb_start_stm == eg_anchor_stm) ? eg_anchor_diff : -eg_anchor_diff);
            const float r_new = std::abs(static_cast<float>(prb_start_score128) / 128.0f - s_fin);
            fork_queue->update_regret_ema(prb_slot, prb_key, r_new, cfg.rgsc_ema_alpha);
        }
        int best_i[2] = {-1, -1};
        float best_r[2] = {-1.0f, -1.0f};
        for (int ti = 0; ti < static_cast<int>(trace.size()); ++ti) {
            const auto& te = trace[static_cast<size_t>(ti)];
            if (!te.is_deep || te.ply < 12 || te.ply > 38) continue;
            if ((te.flags & S32_OFFPOLICY_TRUNC) != 0) continue;
            const float signed_final = static_cast<float>(
                (te.stm_is_black == eg_anchor_stm) ? eg_anchor_diff : -eg_anchor_diff);
            const float r = std::abs(static_cast<float>(te.deep_score128) / 128.0f - signed_final);
            if (r < cfg.rgsc_min_regret) continue;
            if (r > best_r[0]) {
                best_r[1] = best_r[0];
                best_i[1] = best_i[0];
                best_r[0] = r;
                best_i[0] = ti;
            } else if (r > best_r[1]) {
                best_r[1] = r;
                best_i[1] = ti;
            }
        }
        for (int k = 0; k < 2; ++k) {
            if (best_i[k] >= 0) {
                const auto& te = trace[static_cast<size_t>(best_i[k])];
                fork_queue->push_regret(te.P, te.O, static_cast<int>(te.ply), te.stm_is_black, best_r[k]);
                ++worker_stats.rgsc_inserts;
            }
        }
    }

    for (const auto& te : trace) {
        if (!te.is_deep) continue;
        if (cfg.min_record_ply > 0 && static_cast<int>(te.ply) < cfg.min_record_ply) continue;
        Sample32 rs{};
        rs.P            = te.P;
        rs.O            = te.O;
        rs.leaf_val_q8  = score128_to_q8(te.deep_score128);
        rs.td_anchor_q8 = te.td_anchor_q8;
        rs.root_q_q8    = 0;
        rs.weight_q8    = te.weight_q8;
        rs.ply          = te.ply;
        rs.flags        = te.flags;
        rs.depth_eff    = te.depth_eff;
        rs.lambda_q8    = te.lambda_q8;
        rs.gen_id       = cfg.gen_id;
        rs.pair_salt    = 0u;
        out_singles.push_back(rs);
        if (cfg.record_ownership && has_terminal && ((te.flags & S32_OFFPOLICY_TRUNC) == 0u)) {
            out_single_owns.push_back(te.stm_is_black
                ? Ownership16{term_B, term_W}
                : Ownership16{term_W, term_B});
            ++worker_stats.own_samples;
        } else {
            out_single_owns.push_back(Ownership16{});
        }
        ++worker_stats.deep_root_samples;
    }
}

} // namespace detail

template <typename Eval>
inline DcrSelfPlayStats run_selfplay_dcr(const Eval& base_eval,
                                           const std::vector<Eval>& pool_evals,
                                           const search::MpcTable* mpc,
                                           MmapRingBufferV2& ring_v2,
                                           ForkQueue* fork_queue,
                                           const DcrSelfPlayConfig& cfg) {
    const int nthreads = std::max(1, cfg.num_threads);
    const int total_games = std::max(0, cfg.num_games);
    std::unique_ptr<PfspTracker> pfsp_tracker;
    if (cfg.use_pfsp && !pool_evals.empty()) {
        pfsp_tracker = std::make_unique<PfspTracker>(pool_evals.size());
    }
    std::atomic<int> next_game{0};
    std::vector<DcrSelfPlayStats> t_stats(static_cast<size_t>(nthreads));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nthreads));

    const auto t0 = std::chrono::steady_clock::now();
    for (int tid = 0; tid < nthreads; ++tid) {
        workers.emplace_back([&, tid]() {
            search::TranspositionTable tt(cfg.tt_mb_per_thread);
            search::SearchEngine<Eval> champ_engine(tt, mpc, base_eval);
            champ_engine.set_endgame_mo(cfg.mo_eval);
            champ_engine.set_midgame_mo(cfg.mid_mo_eval);
            uint8_t tt_gen = 1u;

            std::unique_ptr<search::TranspositionTable> pool_tt;
            std::vector<std::unique_ptr<search::SearchEngine<Eval>>> pool_engines;
            if (!pool_evals.empty()) {
                pool_tt = std::make_unique<search::TranspositionTable>(16u);
                pool_engines.reserve(pool_evals.size());
                for (const auto& pe : pool_evals) {
                    auto eng = std::make_unique<search::SearchEngine<Eval>>(*pool_tt, mpc, pe);
                    eng->set_endgame_mo(cfg.mo_eval);
                    eng->set_midgame_mo(cfg.mid_mo_eval);
                    pool_engines.push_back(std::move(eng));
                }
            }

            detail::Rng64 rng(cfg.seed ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(tid + 1)));
            auto worker_ts_col = std::make_unique<search::TreeStrapCollector>();
            std::vector<Sample32> singles;
            std::vector<std::pair<Sample32, Sample32>> pairs;
            std::vector<Ownership16> single_owns;
            DcrSelfPlayStats st{};

            while (true) {
                const int gid = next_game.fetch_add(1, std::memory_order_relaxed);
                if (gid >= total_games) break;

                detail::play_dcr_game<Eval>(
                    champ_engine, tt, tt_gen, base_eval, pool_engines, pool_tt.get(),
                    mpc, fork_queue, cfg, rng, singles, pairs, single_owns, st, pfsp_tracker.get(),
                    worker_ts_col.get()
                );
                if (!singles.empty() || !pairs.empty()) {
                    ring_v2.append_samples(singles, pairs, cfg.record_ownership ? &single_owns : nullptr);
                    st.samples_written += static_cast<uint64_t>(singles.size() + pairs.size() * 2u);
                }
                ++st.games_completed;
            }
            t_stats[static_cast<size_t>(tid)] = st;
        });
    }

    for (auto& th : workers) th.join();
    const auto t1 = std::chrono::steady_clock::now();

    DcrSelfPlayStats total{};
    total.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    for (const auto& s : t_stats) {
        total.games_completed   += s.games_completed;
        total.samples_written   += s.samples_written;
        total.total_nodes       += s.total_nodes;
        total.deep_root_samples += s.deep_root_samples;
        total.leaf_samples      += s.leaf_samples;
        total.ood_leaf_samples  += s.ood_leaf_samples;
        total.pair_count        += s.pair_count;
        total.exact_samples     += s.exact_samples;
        total.eg_ood_samples    += s.eg_ood_samples;
        total.fork_starts       += s.fork_starts;
        total.pool_games        += s.pool_games;
        total.pass_samples      += s.pass_samples;
        total.ts_samples        += s.ts_samples;
        total.rgsc_inserts      += s.rgsc_inserts;
        total.own_samples       += s.own_samples;
    }
    if (pfsp_tracker != nullptr) {
        total.pfsp_snapshot = pfsp_tracker->snapshot();
    }
    return total;
}

} // namespace p2c::train
