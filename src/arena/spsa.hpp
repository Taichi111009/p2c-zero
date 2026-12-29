#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <utility>
#include <vector>

#include "arena/arena.hpp"
#include "arena/xot.hpp"
#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/hash.hpp"
#include "core/types.hpp"
#include "eval/eval_common.hpp"
#include "search/mpc.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"

namespace p2c::arena {

struct SpsaParamSpec {
    std::string name;
    double      init   = 0.0;
    double      lo     = 0.0;
    double      hi     = 1.0;
    double      c_end  = 0.05; // Final perturbation amplitude at k = iters
    double      r_end  = 0.05; // Final relative step ratio (a_end = r_end * c_end^2)
    bool        is_int = false;
};

struct SpsaConfig {
    int        iters                  = 100;
    int        pairs_per_iter         = 8;     // B pairs = 2*B games per iteration
    int        num_threads            = 4;
    size_t     tt_mb                  = 16;
    int        game_time_ms           = 500;
    int        time_limit_ms          = 0;
    int        depth                  = 60;
    int        endgame_empties        = 18;
    int        endgame_wld_empties    = 0;
    int        endgame_mpc_empties    = 26;
    float      endgame_mpc_t          = 1.85f;
    int        endgame_mpc_leaf_exact = 14;
    bool       mpc_enabled            = true;
    bool       mpc_dyn_t              = true;
    float      mpc_t_base             = 0.95f;
    bool       multi_stage_mpc        = true;
    bool       static_mpc             = true;
    bool       fast_gate              = false;
    float      fast_gate_mult         = 2.5f;
    bool       fast_move_order        = false;
    bool       midgame_lmr_v2         = false;
    bool       endgame_ladder         = true;
    bool       eg_wld_first           = false;
    bool       cut_asym_mpc           = false;
    float      cut_mpc_t_delta        = 0.12f;
    bool       mid_iir                = false;
    int        iir_min_depth          = 6;
    bool       mid_multicut           = false;
    int        multicut_m             = 6;
    int        multicut_c             = 3;
    bool       disable_lmr            = true;
    bool       mpc_no_recursive       = false;
    bool       mid_mpc_recursive      = false;
    bool       d2_tt_probe            = true;
    bool       mid_mpc_d3             = true;
    bool       forfeit_on_time        = true;
    int        d1_skip_moves_empties  = 20;
    float      static_mpc_d2_t_offset = 0.35f;
    int        mo_1ply_top_k          = 5;
    int        etc_min_depth          = 6;
    bool       use_corr_hist          = false;
    float      corr_hist_scale        = 1.00f;
    bool       mpc_tt_store           = false;
    bool       use_ua_mpc             = false;
    float      ua_mpc_strength        = 1.00f;
    std::shared_ptr<const eval::EndgameMoEval> mo_eval;
    std::shared_ptr<const eval::MidMoEval>     mid_mo_eval;

    // SPSA schedule & utility
    double     alpha                  = 0.602;
    double     gamma                  = 0.101;
    double     stability_A_frac       = 0.10;
    double     w_wdl                  = 0.85;
    double     disc_tau               = 6.0;
    double     polyak_tail_frac       = 0.25;

    // Holdout monitoring & early abort
    int        monitor_every          = 500;   // 0 = disabled
    int        monitor_pairs          = 200;
    double     abort_elo_drop         = -10.0;
    int        abort_consec           = 2;
    uint64_t   seed                   = 0x5A5A2026ULL;

    // File paths
    std::string init_params_file;
    std::string out_final_params;
    std::string out_polyak_params;
    std::string trace_csv;
    bool        verbose               = true;
};

struct SpsaResult {
    int                                        completed_iters  = 0;
    int                                        total_games      = 0;
    bool                                       aborted_early    = false;
    bool                                       save_ok          = true;
    double                                     elapsed_sec      = 0.0;
    double                                     last_monitor_elo = 0.0;
    std::vector<std::pair<std::string, double>> final_params;
    std::vector<std::pair<std::string, double>> polyak_params;
};

// Odd-symmetric hybrid WDL + smooth disc-diff utility in [-1, +1].
inline double spsa_game_utility(int disc_diff, double w_wdl = 0.85, double tau = 6.0) noexcept {
    const double wdl  = (disc_diff > 0) ? 1.0 : ((disc_diff < 0) ? -1.0 : 0.0);
    const double soft = std::tanh(static_cast<double>(disc_diff) / std::max(1e-6, tau));
    return w_wdl * wdl + (1.0 - w_wdl) * soft;
}

// Generate `count` balanced 8..10-ply openings strictly disjoint (under all 8 D4 symmetries)
// from `holdout_xot` and self-deduplicated.
template <typename Eval>
inline std::vector<XotOpening> generate_spsa_training_openings(
    const Eval& eval,
    const std::vector<XotOpening>& holdout_xot,
    size_t count = 512,
    double max_abs_eval_discs = 4.0,
    uint64_t seed = 0x5A5A09E4ULL) {
    std::unordered_set<uint64_t> blocked;
    blocked.reserve((holdout_xot.size() + count) * 8u + 64u);

    auto insert_d4 = [&](uint64_t P, uint64_t O) {
        for (int sym = 0; sym < 8; ++sym) {
            const uint64_t tp = eval::transform_bb(P, sym);
            const uint64_t to = eval::transform_bb(O, sym);
            blocked.insert(hash_board(tp, to));
        }
    };

    for (const auto& op : holdout_xot) {
        insert_d4(op.board.P, op.board.O);
    }

    uint64_t st = seed ^ 0x9E3779B97F4A7C15ULL;
    auto rng = [&]() noexcept -> uint64_t {
        uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    std::vector<XotOpening> out;
    out.reserve(count);

    const size_t max_attempts = count * 400u + 20000u;
    for (size_t att = 0; att < max_attempts && out.size() < count; ++att) {
        const int target_ply = 8 + static_cast<int>(rng() % 3ULL); // 8..10 ply
        Board b = Board::initial();
        std::string line;
        std::vector<int> seq;
        seq.reserve(static_cast<size_t>(target_ply));
        bool ok = true;

        for (int p = 0; p < target_ply; ++p) {
            const uint64_t m = bb::get_moves(b.P, b.O);
            if (m == 0ULL) {
                ok = false;
                break;
            }
            const int cnt = bb::popcount(m);
            int pick = static_cast<int>(rng() % static_cast<uint64_t>(cnt));
            uint64_t tmp = m;
            int sq = MOVE_NONE;
            while (pick-- >= 0) {
                sq = bb::ctz(tmp);
                tmp &= (tmp - 1ULL);
            }
            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            seq.push_back(sq);
            line += sq_to_str(sq);
        }
        if (!ok || b.empties() <= 0) continue;
        if (bb::get_moves(b.P, b.O) == 0ULL) continue; // Ensure non-terminal & active stm

        const uint64_t h = hash_board(b.P, b.O);
        if (blocked.find(h) != blocked.end()) continue;

        const auto eo = eval.evaluate_stateless(b.P, b.O, target_ply);
        const double discs = std::abs(static_cast<double>(eo.score)) / static_cast<double>(SCORE_UNIT);
        if (discs > max_abs_eval_discs) continue;

        insert_d4(b.P, b.O);
        XotOpening op{};
        op.line  = std::move(line);
        op.board = b;
        op.ply   = target_ply;
        op.moves = std::move(seq);
        out.push_back(std::move(op));
    }
    return out;
}

// Group 1 (13 vars): MPC / Move Ordering / Search pruning parameters
inline std::vector<SpsaParamSpec> make_spsa_group1_specs(
    const search::SearchConfig& base = search::SearchConfig{}) {
    return {
        {"mpc_t_base",             static_cast<double>(base.mpc_t_base),             0.65, 1.35, 0.05, 0.06, false},
        {"eg_k_scale",             static_cast<double>(base.eg_k_scale),            -0.35, 0.50, 0.06, 0.08, false},
        {"mpc_dyn_t_slope",        static_cast<double>(base.mpc_dyn_t_slope),        0.00, 0.12, 0.015, 0.08, false},
        {"static_mpc_d2_t_offset", static_cast<double>(base.static_mpc_d2_t_offset), 0.00, 1.00, 0.08, 0.08, false},
        {"mid_mpc_d3_t_offset",    static_cast<double>(base.mid_mpc_d3_t_offset),   -0.20, 0.60, 0.08, 0.08, false},
        {"static_mpc_d8_t_offset", static_cast<double>(base.static_mpc_d8_t_offset), 0.50, 2.00, 0.12, 0.08, false},
        {"mid_mpc_gate_k",         static_cast<double>(base.mid_mpc_gate_k),         0.10, 1.50, 0.10, 0.08, false},
        {"eg_mpc_gate_k",          static_cast<double>(base.eg_mpc_gate_k),          0.30, 2.00, 0.12, 0.08, false},
        {"rec_var_w_eg",           static_cast<double>(base.rec_var_w_eg),           0.00, 0.60, 0.05, 0.08, false},
        {"eg_child_t_offset",      static_cast<double>(base.eg_child_t_offset),      0.00, 1.20, 0.08, 0.08, false},
        {"mo_1ply_top_k",          static_cast<double>(base.mo_1ply_top_k),          1.0, 12.0,  1.0,  0.10, true},
        {"etc_min_depth",          static_cast<double>(base.etc_min_depth),          4.0, 10.0,  1.0,  0.10, true},
        {"d1_skip_moves_empties",  static_cast<double>(base.d1_skip_moves_empties), 14.0, 32.0,  2.0,  0.10, true},
    };
}

// Group 2 (7 vars): Time Management & Endgame Ladder parameters
inline std::vector<SpsaParamSpec> make_spsa_group2_specs(
    const search::SearchConfig& base = search::SearchConfig{}) {
    return {
        {"tm_w_open",             static_cast<double>(base.tm_w_open),             0.40, 1.60, 0.10, 0.08, false},
        {"tm_w_mid_late",         static_cast<double>(base.tm_w_mid_late),         0.80, 2.50, 0.12, 0.08, false},
        {"tm_w_eg_21_24",         static_cast<double>(base.tm_w_eg_21_24),         1.00, 3.20, 0.15, 0.08, false},
        {"tm_hard_mult",          static_cast<double>(base.tm_hard_mult),          0.65, 1.50, 0.08, 0.08, false},
        {"tm_pred_2ply_coef",     static_cast<double>(base.tm_pred_2ply_coef),     0.45, 1.35, 0.08, 0.08, false},
        {"eg_borrow_scale",       static_cast<double>(base.eg_borrow_scale),       0.50, 2.00, 0.12, 0.08, false},
        {"eg_ladder_kappa_scale", static_cast<double>(base.eg_ladder_kappa_scale), 0.50, 1.80, 0.10, 0.08, false},
    };
}

// All 20 SPSA-tunable variables
inline std::vector<SpsaParamSpec> make_spsa_all_specs(
    const search::SearchConfig& base = search::SearchConfig{}) {
    auto g1 = make_spsa_group1_specs(base);
    auto g2 = make_spsa_group2_specs(base);
    g1.insert(g1.end(), g2.begin(), g2.end());
    return g1;
}

template <typename Eval>
inline SpsaResult run_spsa_tune(const Eval& eval,
                                const search::MpcTable* mpc,
                                const std::vector<XotOpening>& train_openings,
                                const std::vector<XotOpening>& holdout_xot,
                                const std::vector<SpsaParamSpec>& specs,
                                const SpsaConfig& cfg) {
    SpsaResult res{};
    if (specs.empty() || train_openings.empty() || cfg.iters <= 0 || cfg.pairs_per_iter <= 0) {
        return res;
    }

    const auto t_start = std::chrono::steady_clock::now();

    // Build base SearchConfig and optionally warm-start from init_params_file
    search::SearchConfig base_scfg{};
    base_scfg.max_depth              = cfg.depth;
    base_scfg.time_limit_ms          = cfg.time_limit_ms;
    base_scfg.endgame_exact_empties  = cfg.endgame_empties;
    base_scfg.endgame_wld_empties    = cfg.endgame_wld_empties;
    base_scfg.endgame_mpc_empties    = cfg.endgame_mpc_empties;
    base_scfg.endgame_mpc_t          = cfg.endgame_mpc_t;
    base_scfg.endgame_mpc_leaf_exact = cfg.endgame_mpc_leaf_exact;
    base_scfg.num_threads            = 1;
    base_scfg.mpc_enabled            = cfg.mpc_enabled && (mpc != nullptr);
    base_scfg.mpc_dyn_t              = cfg.mpc_dyn_t;
    base_scfg.mpc_t_base             = cfg.mpc_t_base;
    base_scfg.multi_stage_mpc        = cfg.multi_stage_mpc;
    base_scfg.static_mpc             = cfg.static_mpc;
    base_scfg.fast_gate              = cfg.fast_gate;
    base_scfg.fast_gate_mult         = cfg.fast_gate_mult;
    base_scfg.fast_move_order        = cfg.fast_move_order;
    base_scfg.midgame_lmr_v2         = cfg.midgame_lmr_v2;
    base_scfg.endgame_ladder         = cfg.endgame_ladder;
    base_scfg.eg_wld_first           = cfg.eg_wld_first;
    base_scfg.cut_asym_mpc           = cfg.cut_asym_mpc;
    base_scfg.cut_mpc_t_delta        = cfg.cut_mpc_t_delta;
    base_scfg.mid_iir                = cfg.mid_iir;
    base_scfg.iir_min_depth          = cfg.iir_min_depth;
    base_scfg.mid_multicut           = cfg.mid_multicut;
    base_scfg.multicut_m             = cfg.multicut_m;
    base_scfg.multicut_c             = cfg.multicut_c;
    base_scfg.disable_lmr            = cfg.disable_lmr;
    base_scfg.mpc_no_recursive       = cfg.mpc_no_recursive;
    base_scfg.mid_mpc_recursive      = cfg.mid_mpc_recursive;
    base_scfg.d2_tt_probe            = cfg.d2_tt_probe;
    base_scfg.mid_mpc_d3             = cfg.mid_mpc_d3;
    base_scfg.d1_skip_moves_empties  = cfg.d1_skip_moves_empties;
    base_scfg.static_mpc_d2_t_offset = cfg.static_mpc_d2_t_offset;
    base_scfg.mo_1ply_top_k          = cfg.mo_1ply_top_k;
    base_scfg.etc_min_depth          = cfg.etc_min_depth;
    base_scfg.use_corr_hist          = cfg.use_corr_hist;
    base_scfg.corr_hist_scale        = cfg.corr_hist_scale;
    base_scfg.mpc_tt_store           = cfg.mpc_tt_store;
    base_scfg.use_ua_mpc             = cfg.use_ua_mpc;
    base_scfg.ua_mpc_strength        = cfg.ua_mpc_strength;
    std::vector<std::string> loaded_keys;
    if (!cfg.init_params_file.empty()) {
        (void)search::load_search_params_file(cfg.init_params_file, base_scfg, &loaded_keys);
    }

    const size_t D = specs.size();
    std::vector<double> theta(D, 0.0);
    for (size_t i = 0; i < D; ++i) {
        double init_v = specs[i].init;
        double loaded_v = 0.0;
        if (std::find(loaded_keys.begin(), loaded_keys.end(), specs[i].name) != loaded_keys.end() &&
            search::get_search_param_kv(base_scfg, specs[i].name, loaded_v)) {
            init_v = loaded_v;
        }
        theta[i] = std::clamp(init_v, specs[i].lo, specs[i].hi);
    }

    // Deterministic RNG for Rademacher perturbations, stochastic int rounding, and opening selection
    uint64_t rng_st = cfg.seed ^ 0xD1B54A32D192ED03ULL;
    auto rng_u64 = [&]() noexcept -> uint64_t {
        uint64_t z = (rng_st += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    auto rng_unit = [&]() noexcept -> double {
        return static_cast<double>(rng_u64() >> 11) * (1.0 / 9007199254740992.0);
    };

    auto apply_theta_to_cfg = [&](const std::vector<double>& th, bool stochastic_round) -> search::SearchConfig {
        search::SearchConfig sc = base_scfg;
        for (size_t i = 0; i < D; ++i) {
            double v = std::clamp(th[i], specs[i].lo, specs[i].hi);
            if (specs[i].is_int) {
                if (stochastic_round) {
                    const double fl = std::floor(v);
                    const double frac = v - fl;
                    v = (rng_unit() < frac) ? (fl + 1.0) : fl;
                } else {
                    v = std::round(v);
                }
                v = std::clamp(v, specs[i].lo, specs[i].hi);
            }
            (void)search::apply_search_param_kv(sc, specs[i].name, v);
        }
        return sc;
    };

    std::ofstream trace_ofs;
    if (!cfg.trace_csv.empty()) {
        trace_ofs.open(cfg.trace_csv, std::ios::trunc);
        if (trace_ofs) {
            trace_ofs << "iter,games,mean_util,monitor_elo";
            for (const auto& sp : specs) {
                trace_ofs << ',' << sp.name;
            }
            trace_ofs << '\n';
        }
    }

    // Persistent worker pool (spawned once for the entire SPSA run; game-level dispatch)
    const int games_per_iter = cfg.pairs_per_iter * 2;
    const int nthreads = std::max(1, std::min(cfg.num_threads, games_per_iter));
    std::mutex mtx;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    uint64_t work_gen = 0;
    int active_workers = 0;
    bool stop_workers = false;

    search::SearchConfig shared_cfg_plus{};
    search::SearchConfig shared_cfg_minus{};
    std::vector<size_t> iter_op_indices(static_cast<size_t>(cfg.pairs_per_iter), 0);
    std::atomic<int> next_game{0};
    std::vector<double> iter_game_utils(static_cast<size_t>(games_per_iter), 0.0);
    std::vector<uint8_t> iter_game_done(static_cast<size_t>(games_per_iter), 0u);

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nthreads));
    for (int tid = 0; tid < nthreads; ++tid) {
        workers.emplace_back([&]() {
            search::TranspositionTable tt_p(cfg.tt_mb);
            search::TranspositionTable tt_m(cfg.tt_mb);
            search::SearchEngine<Eval> eng_p(tt_p, mpc, eval);
            search::SearchEngine<Eval> eng_m(tt_m, mpc, eval);
            eng_p.set_endgame_mo(cfg.mo_eval);
            eng_m.set_endgame_mo(cfg.mo_eval);
            eng_p.set_midgame_mo(cfg.mid_mo_eval);
            eng_m.set_midgame_mo(cfg.mid_mo_eval);

            uint64_t local_gen = 0;
            while (true) {
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_work.wait(lk, [&]() { return stop_workers || work_gen != local_gen; });
                    if (stop_workers) break;
                    local_gen = work_gen;
                }

                while (true) {
                    const int gid = next_game.fetch_add(1, std::memory_order_relaxed);
                    if (gid >= games_per_iter) break;
                    const int pid = gid >> 1;
                    const bool plus_is_black = ((gid & 1) == 0);
                    const XotOpening& op = train_openings[iter_op_indices[static_cast<size_t>(pid)]];
                    uint64_t dummy_nodes = 0;

                    tt_p.clear();
                    tt_m.clear();
                    eng_p.clear_aux_tt();
                    eng_m.clear_aux_tt();
                    if (plus_is_black) {
                        const int diff = play_single_arena_game(
                            eng_p, eng_m, op, shared_cfg_plus, shared_cfg_minus,
                            dummy_nodes, cfg.game_time_ms, nullptr, nullptr, cfg.forfeit_on_time
                        );
                        iter_game_utils[static_cast<size_t>(gid)] = spsa_game_utility(diff, cfg.w_wdl, cfg.disc_tau);
                    } else {
                        const int diff = play_single_arena_game(
                            eng_m, eng_p, op, shared_cfg_minus, shared_cfg_plus,
                            dummy_nodes, cfg.game_time_ms, nullptr, nullptr, cfg.forfeit_on_time
                        );
                        iter_game_utils[static_cast<size_t>(gid)] = spsa_game_utility(-diff, cfg.w_wdl, cfg.disc_tau);
                    }
                    iter_game_done[static_cast<size_t>(gid)] = 1u;
                }

                {
                    std::lock_guard<std::mutex> lk(mtx);
                    if (--active_workers == 0) {
                        cv_done.notify_one();
                    }
                }
            }
        });
    }

    struct WorkerJoiner {
        std::mutex& m;
        std::condition_variable& cv;
        bool& stop;
        std::vector<std::thread>& ws;
        ~WorkerJoiner() {
            {
                std::lock_guard<std::mutex> lk(m);
                stop = true;
            }
            cv.notify_all();
            for (auto& w : ws) {
                if (w.joinable()) w.join();
            }
        }
    } joiner{mtx, cv_work, stop_workers, workers};

    const double N_d = static_cast<double>(cfg.iters);
    const double A_d = std::max(1.0, cfg.stability_A_frac * N_d);
    std::vector<std::vector<double>> history;
    history.reserve(static_cast<size_t>(cfg.iters));

    std::vector<double> delta(D, 0.0);
    std::vector<double> c_k(D, 0.0);
    std::vector<double> th_plus(D, 0.0);
    std::vector<double> th_minus(D, 0.0);

    int consec_bad_mon = 0;

    for (int iter = 0; iter < cfg.iters; ++iter) {
        const double k1 = static_cast<double>(iter + 1);
        const double c_mult = std::pow(N_d / k1, cfg.gamma);
        const double a_mult = std::pow((N_d + A_d) / (k1 + A_d), cfg.alpha);

        for (size_t i = 0; i < D; ++i) {
            delta[i] = ((rng_u64() & 1ULL) == 0ULL) ? 1.0 : -1.0;
            c_k[i] = specs[i].c_end * c_mult;
            th_plus[i]  = std::clamp(theta[i] + c_k[i] * delta[i], specs[i].lo, specs[i].hi);
            th_minus[i] = std::clamp(theta[i] - c_k[i] * delta[i], specs[i].lo, specs[i].hi);
        }

        shared_cfg_plus  = apply_theta_to_cfg(th_plus, true);
        shared_cfg_minus = apply_theta_to_cfg(th_minus, true);

        for (int p = 0; p < cfg.pairs_per_iter; ++p) {
            iter_op_indices[static_cast<size_t>(p)] =
                static_cast<size_t>(rng_u64() % static_cast<uint64_t>(train_openings.size()));
        }

        next_game.store(0, std::memory_order_relaxed);
        std::fill(iter_game_done.begin(), iter_game_done.end(), 0u);
        {
            std::lock_guard<std::mutex> lk(mtx);
            active_workers = nthreads;
            ++work_gen;
        }
        cv_work.notify_all();

        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&]() { return active_workers == 0; });
        }

        double iter_util_sum = 0.0;
        int iter_game_cnt = 0;
        for (int gid = 0; gid < games_per_iter; ++gid) {
            if (iter_game_done[static_cast<size_t>(gid)] != 0u) {
                iter_util_sum += iter_game_utils[static_cast<size_t>(gid)];
                ++iter_game_cnt;
            }
        }
        const double mean_u = (iter_game_cnt > 0)
            ? (iter_util_sum / static_cast<double>(iter_game_cnt))
            : 0.0;
        res.total_games += iter_game_cnt;
        res.completed_iters = iter + 1;

        for (size_t i = 0; i < D; ++i) {
            const double span = th_plus[i] - th_minus[i];
            if (std::abs(span) < 1e-12) continue;
            const double a_k = specs[i].r_end * specs[i].c_end * specs[i].c_end * a_mult;
            double step = a_k * (mean_u / (0.5 * span));
            const double max_step = 0.5 * c_k[i];
            step = std::clamp(step, -max_step, max_step);
            theta[i] = std::clamp(theta[i] + step, specs[i].lo, specs[i].hi);
        }
        history.push_back(theta);

        double mon_elo = 0.0;
        bool did_mon = false;
        if (cfg.monitor_every > 0 && !holdout_xot.empty() && cfg.monitor_pairs > 0 &&
            ((iter + 1) % cfg.monitor_every == 0)) {
            did_mon = true;
            const std::string tmp_p = "/tmp/p2c_spsa_mon_" + std::to_string(static_cast<long>(::getpid())) +
                                      "_" + std::to_string(iter + 1) + ".txt";
            struct TempFileGuard {
                std::string path;
                ~TempFileGuard() {
                    if (!path.empty()) (void)std::remove(path.c_str());
                }
            } tmp_guard{tmp_p};
            std::vector<std::pair<std::string, double>> cur_kvs;
            cur_kvs.reserve(D);
            for (size_t i = 0; i < D; ++i) {
                const double v = specs[i].is_int ? std::round(theta[i]) : theta[i];
                cur_kvs.emplace_back(specs[i].name, std::clamp(v, specs[i].lo, specs[i].hi));
            }
            bool mon_file_ok = false;
            {
                std::ofstream mofs(tmp_p, std::ios::trunc);
                if (mofs) {
                    if (!cfg.init_params_file.empty()) {
                        std::ifstream mifs(cfg.init_params_file);
                        if (mifs && mifs.peek() != std::ifstream::traits_type::eof()) {
                            mofs << mifs.rdbuf() << '\n';
                        }
                    }
                    mofs << "# SPSA monitor candidate\n";
                    char mbuf[64];
                    for (const auto& kv : cur_kvs) {
                        std::snprintf(mbuf, sizeof(mbuf), "%.6f", kv.second);
                        mofs << kv.first << "=" << mbuf << '\n';
                    }
                    mofs.flush();
                    mon_file_ok = static_cast<bool>(mofs);
                }
            }
            if (!mon_file_ok) {
                std::fprintf(stderr, "Warning: failed to write SPSA monitor params '%s'; skipping monitor\n",
                             tmp_p.c_str());
                (void)std::remove(tmp_p.c_str());
                did_mon = false;
            } else {
            ArenaConfig acfg{};
            acfg.depth                  = cfg.depth;
            acfg.time_limit_ms          = cfg.time_limit_ms;
            acfg.game_time_ms           = cfg.game_time_ms;
            acfg.endgame_empties        = cfg.endgame_empties;
            acfg.cand_endgame_wld_empties = cfg.endgame_wld_empties;
            acfg.base_endgame_wld_empties = cfg.endgame_wld_empties;
            acfg.endgame_mpc_empties    = cfg.endgame_mpc_empties;
            acfg.endgame_mpc_t          = cfg.endgame_mpc_t;
            acfg.endgame_mpc_leaf_exact = cfg.endgame_mpc_leaf_exact;
            acfg.cand_multi_stage_mpc   = cfg.multi_stage_mpc;
            acfg.base_multi_stage_mpc   = cfg.multi_stage_mpc;
            acfg.cand_static_mpc        = cfg.static_mpc;
            acfg.base_static_mpc        = cfg.static_mpc;
            acfg.cand_fast_gate         = cfg.fast_gate;
            acfg.base_fast_gate         = cfg.fast_gate;
            acfg.fast_gate_mult         = cfg.fast_gate_mult;
            acfg.cand_fast_move_order   = cfg.fast_move_order;
            acfg.base_fast_move_order   = cfg.fast_move_order;
            acfg.cand_midgame_lmr_v2    = cfg.midgame_lmr_v2;
            acfg.base_midgame_lmr_v2    = cfg.midgame_lmr_v2;
            acfg.cand_endgame_ladder    = cfg.endgame_ladder;
            acfg.base_endgame_ladder    = cfg.endgame_ladder;
            acfg.cand_eg_wld_first      = cfg.eg_wld_first;
            acfg.base_eg_wld_first      = cfg.eg_wld_first;
            acfg.cand_cut_asym_mpc      = cfg.cut_asym_mpc;
            acfg.base_cut_asym_mpc      = cfg.cut_asym_mpc;
            acfg.cut_mpc_t_delta        = cfg.cut_mpc_t_delta;
            acfg.cand_mid_iir           = cfg.mid_iir;
            acfg.base_mid_iir           = cfg.mid_iir;
            acfg.iir_min_depth          = cfg.iir_min_depth;
            acfg.cand_mid_multicut      = cfg.mid_multicut;
            acfg.base_mid_multicut      = cfg.mid_multicut;
            acfg.multicut_m             = cfg.multicut_m;
            acfg.multicut_c             = cfg.multicut_c;
            acfg.cand_disable_lmr       = cfg.disable_lmr;
            acfg.base_disable_lmr       = cfg.disable_lmr;
            acfg.cand_mpc_no_recursive  = cfg.mpc_no_recursive;
            acfg.base_mpc_no_recursive  = cfg.mpc_no_recursive;
            acfg.cand_mid_mpc_recursive = cfg.mid_mpc_recursive;
            acfg.base_mid_mpc_recursive = cfg.mid_mpc_recursive;
            acfg.d2_tt_probe            = cfg.d2_tt_probe;
            acfg.mid_mpc_d3             = cfg.mid_mpc_d3;
            acfg.forfeit_on_time        = cfg.forfeit_on_time;
            acfg.d1_skip_moves_empties  = cfg.d1_skip_moves_empties;
            acfg.static_mpc_d2_t_offset = cfg.static_mpc_d2_t_offset;
            acfg.mo_1ply_top_k          = cfg.mo_1ply_top_k;
            acfg.etc_min_depth          = cfg.etc_min_depth;
            acfg.cand_use_corr_hist     = cfg.use_corr_hist;
            acfg.base_use_corr_hist     = cfg.use_corr_hist;
            acfg.corr_hist_scale        = cfg.corr_hist_scale;
            acfg.cand_mpc_tt_store      = cfg.mpc_tt_store;
            acfg.base_mpc_tt_store      = cfg.mpc_tt_store;
            acfg.cand_use_ua_mpc        = cfg.use_ua_mpc;
            acfg.base_use_ua_mpc        = cfg.use_ua_mpc;
            acfg.ua_mpc_strength        = cfg.ua_mpc_strength;
            acfg.cand_mo_eval           = cfg.mo_eval;
            acfg.base_mo_eval           = cfg.mo_eval;
            acfg.cand_mid_mo_eval       = cfg.mid_mo_eval;
            acfg.base_mid_mo_eval       = cfg.mid_mo_eval;
            acfg.num_threads            = std::max(1, cfg.num_threads);
            acfg.tt_mb                  = cfg.tt_mb;
            acfg.smp                    = false;
            acfg.mpc_enabled            = cfg.mpc_enabled && (mpc != nullptr);
            acfg.mpc_dyn_t              = cfg.mpc_dyn_t;
            acfg.mpc_t_base             = cfg.mpc_t_base;
            acfg.cand_params_file       = tmp_p;
            acfg.base_params_file       = cfg.init_params_file;
            acfg.sprt.max_games         = cfg.monitor_pairs * 2;
            acfg.sprt.elo0              = 0.0;
            acfg.sprt.elo1              = 0.01;
            acfg.sprt.alpha             = 1e-12;
            acfg.sprt.beta              = 1e-12;

            const auto mon_res = run_xot_arena(eval, mpc, eval, mpc, holdout_xot, acfg);
            (void)std::remove(tmp_p.c_str());
            mon_elo = mon_res.sprt.elo();
            res.last_monitor_elo = mon_elo;

            if (cfg.verbose) {
                std::printf("[SPSA iter %d/%d] mean_u=%+.4f | Holdout(%d pairs): Elo=%+.1f +/-%.1f\n",
                            iter + 1, cfg.iters, mean_u, cfg.monitor_pairs,
                            mon_elo, mon_res.sprt.elo_ci95());
            }
            if (mon_elo <= cfg.abort_elo_drop) {
                ++consec_bad_mon;
                if (cfg.abort_consec > 0 && consec_bad_mon >= cfg.abort_consec) {
                    res.aborted_early = true;
                }
            } else {
                consec_bad_mon = 0;
            }
            }
        } else if (cfg.verbose) {
            std::printf("[SPSA iter %d/%d] mean_u=%+.4f games=%d\n",
                        iter + 1, cfg.iters, mean_u, res.total_games);
        }

        if (trace_ofs) {
            trace_ofs << (iter + 1) << ',' << res.total_games << ',' << mean_u << ',';
            if (did_mon) trace_ofs << mon_elo;
            for (size_t i = 0; i < D; ++i) {
                trace_ofs << ',' << theta[i];
            }
            trace_ofs << '\n';
            trace_ofs.flush();
        }

        if (res.aborted_early) break;
    }

    // Build final and Polyak-Ruppert suffix-averaged parameter lists
    res.final_params.reserve(D);
    res.polyak_params.reserve(D);
    const size_t H = history.size();
    const size_t tail_len = std::max<size_t>(
        1u, static_cast<size_t>(std::lround(static_cast<double>(H) * std::clamp(cfg.polyak_tail_frac, 0.05, 1.0))));
    const size_t tail_start = (H > tail_len) ? (H - tail_len) : 0u;

    for (size_t i = 0; i < D; ++i) {
        double fval = std::clamp(theta[i], specs[i].lo, specs[i].hi);
        if (specs[i].is_int) fval = std::clamp(std::round(fval), specs[i].lo, specs[i].hi);
        res.final_params.emplace_back(specs[i].name, fval);

        double psum = 0.0;
        for (size_t h = tail_start; h < H; ++h) {
            psum += history[h][i];
        }
        double pval = std::clamp(psum / static_cast<double>(H - tail_start), specs[i].lo, specs[i].hi);
        if (specs[i].is_int) pval = std::clamp(std::round(pval), specs[i].lo, specs[i].hi);
        res.polyak_params.emplace_back(specs[i].name, pval);
    }

    auto build_merged_kvs = [&](const std::vector<std::pair<std::string, double>>& tuned) {
        std::vector<std::pair<std::string, double>> merged;
        if (!cfg.init_params_file.empty()) {
            std::unordered_set<std::string> tuned_keys;
            tuned_keys.reserve(tuned.size() * 2u + 1u);
            for (const auto& kv : tuned) tuned_keys.insert(kv.first);

            std::ifstream ifs(cfg.init_params_file);
            auto trim = [](std::string str) -> std::string {
                size_t b = 0;
                while (b < str.size() && (str[b] == ' ' || str[b] == '\t' || str[b] == '\r' || str[b] == '\n')) ++b;
                size_t e = str.size();
                while (e > b && (str[e - 1] == ' ' || str[e - 1] == '\t' || str[e - 1] == '\r' || str[e - 1] == '\n')) --e;
                return str.substr(b, e - b);
            };
            std::string ln;
            while (std::getline(ifs, ln)) {
                const size_t hp = ln.find('#');
                if (hp != std::string::npos) ln.erase(hp);
                ln = trim(ln);
                if (ln.empty()) continue;
                const size_t eq = ln.find('=');
                if (eq == std::string::npos) continue;
                const std::string k = trim(ln.substr(0, eq));
                const std::string vs = trim(ln.substr(eq + 1));
                if (k.empty() || vs.empty() || tuned_keys.find(k) != tuned_keys.end()) continue;
                char* endp = nullptr;
                const double v = std::strtod(vs.c_str(), &endp);
                if (endp != vs.c_str() && *endp == '\0' && std::isfinite(v)) {
                    merged.emplace_back(k, v);
                }
            }
        }
        merged.insert(merged.end(), tuned.begin(), tuned.end());
        return merged;
    };

    if (!cfg.out_final_params.empty()) {
        if (!search::save_search_params_file(
                cfg.out_final_params, build_merged_kvs(res.final_params),
                "Phase E22-C SPSA final parameters (iters=" + std::to_string(res.completed_iters) + ")")) {
            std::fprintf(stderr, "Error: failed to save SPSA params to '%s'\n", cfg.out_final_params.c_str());
            res.save_ok = false;
        }
    }
    if (!cfg.out_polyak_params.empty()) {
        if (!search::save_search_params_file(
                cfg.out_polyak_params, build_merged_kvs(res.polyak_params),
                "Phase E22-C SPSA Polyak-Ruppert suffix-averaged parameters (iters=" +
                    std::to_string(res.completed_iters) + ")")) {
            std::fprintf(stderr, "Error: failed to save SPSA params to '%s'\n", cfg.out_polyak_params.c_str());
            res.save_ok = false;
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    res.elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();
    return res;
}

} // namespace p2c::arena
