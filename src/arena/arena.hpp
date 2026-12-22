#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "arena/sprt.hpp"
#include "arena/xot.hpp"
#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/types.hpp"
#include "search/mpc.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"

namespace p2c::arena {

struct ArenaConfig {
    int        depth                    = 4;
    int        time_limit_ms            = 0;
    int        game_time_ms             = 0;
    int        endgame_empties          = 12;
    int        endgame_mpc_empties      = 0;
    int        cand_endgame_mpc_empties = -1;    // < 0: inherit endgame_mpc_empties
    int        base_endgame_mpc_empties = -1;    // < 0: inherit endgame_mpc_empties
    float      endgame_mpc_t            = 1.85f;
    int        endgame_mpc_leaf_exact   = 12;
    int        cand_endgame_wld_empties = 0;
    int        base_endgame_wld_empties = 0;
    bool       cand_multi_stage_mpc     = false;
    bool       base_multi_stage_mpc     = false;
    bool       cand_static_mpc          = false;
    bool       base_static_mpc          = false;
    bool       cand_fast_gate           = false;
    bool       base_fast_gate           = false;
    float      fast_gate_mult           = 2.5f;
    float      cand_fast_gate_mult      = -1.0f; // < 0: inherit fast_gate_mult
    float      base_fast_gate_mult      = -1.0f; // < 0: inherit fast_gate_mult
    bool       cand_fast_move_order     = false;
    bool       base_fast_move_order     = false;
    bool       cand_midgame_lmr_v2      = false;
    bool       base_midgame_lmr_v2      = false;
    bool       cand_endgame_ladder      = false;
    bool       base_endgame_ladder      = false;
    bool       cand_eg_wld_first        = false;
    bool       base_eg_wld_first        = false;
    bool       cand_cut_asym_mpc        = false;
    bool       base_cut_asym_mpc        = false;
    float      cut_mpc_t_delta          = 0.12f;
    bool       cand_mid_iir             = false;
    bool       base_mid_iir             = false;
    int        iir_min_depth            = 6;
    bool       cand_mid_multicut        = false;
    bool       base_mid_multicut        = false;
    int        multicut_m               = 6;
    int        multicut_c               = 3;
    bool       cand_disable_lmr         = true;
    bool       base_disable_lmr         = true;
    bool       cand_mpc_no_recursive    = false;
    bool       base_mpc_no_recursive    = false;
    bool       cand_mid_mpc_recursive   = false;
    bool       base_mid_mpc_recursive   = false;
    int        d1_skip_moves_empties    = 20;
    bool       d2_tt_probe              = true;
    float      static_mpc_d2_t_offset   = 0.35f;
    bool       mid_mpc_d3               = true;
    int        mo_1ply_top_k            = 5;
    int        etc_min_depth            = 6;
    bool       cand_use_corr_hist       = false;
    bool       base_use_corr_hist       = false;
    float      corr_hist_scale          = 1.00f;
    bool       cand_mpc_tt_store        = false;
    bool       base_mpc_tt_store        = false;
    bool       cand_use_ua_mpc          = false;
    bool       base_use_ua_mpc          = false;
    float      ua_mpc_strength          = 1.00f;
    std::shared_ptr<const eval::EndgameMoEval> cand_mo_eval;
    std::shared_ptr<const eval::EndgameMoEval> base_mo_eval;
    std::shared_ptr<const eval::MidMoEval>     cand_mid_mo_eval;
    std::shared_ptr<const eval::MidMoEval>     base_mid_mo_eval;
    int        num_threads              = 4;
    size_t     tt_mb                    = 32;
    bool       smp                      = false; // false: num_threads parallel pair workers; true: num_threads Lazy SMP per move
    bool       mpc_enabled              = false;
    bool       mpc_dyn_t                = true;
    float      mpc_t_base               = 1.55f;
    bool       forfeit_on_time          = false;
    std::string cand_params_file;
    std::string base_params_file;
    SprtConfig sprt{};
};

struct ArenaSideStats {
    uint64_t nodes     = 0;
    uint64_t moves     = 0;
    uint64_t depth_sum = 0;
    double   sec       = 0.0;
};

struct ArenaResult {
    PentanomialSprt sprt;
    SprtState       final_state = SprtState::RUNNING;
    double          elapsed_sec = 0.0;
    uint64_t        total_nodes = 0;
    ArenaSideStats  cand_stats{};
    ArenaSideStats  base_stats{};

    explicit ArenaResult(SprtConfig s = SprtConfig{}) : sprt(s) {}
};

template <typename EvalBlack, typename EvalWhite>
inline int play_single_arena_game(search::SearchEngine<EvalBlack>& eng_b,
                                  search::SearchEngine<EvalWhite>& eng_w,
                                  const XotOpening& op,
                                  const search::SearchConfig& cfg_b,
                                  const search::SearchConfig& cfg_w,
                                  uint64_t& nodes_out,
                                  int game_time_ms = 0,
                                  ArenaSideStats* black_stats = nullptr,
                                  ArenaSideStats* white_stats = nullptr,
                                  bool forfeit_on_time = false) {
    Board b = op.board;
    int ply = op.ply;
    bool stm_is_black = ((ply & 1) == 0);
    int consec_pass = 0;
    int64_t rem_b_us = static_cast<int64_t>(game_time_ms) * 1000LL;
    int64_t rem_w_us = static_cast<int64_t>(game_time_ms) * 1000LL;

    while (b.empties() > 0 && consec_pass < 2) {
        const uint64_t m = bb::get_moves(b.P, b.O);
        if (m == 0ULL) {
            if (bb::get_moves(b.O, b.P) == 0ULL) break;
            b = apply_pass(b);
            stm_is_black = !stm_is_black;
            ++consec_pass;
            continue;
        }
        consec_pass = 0;

        search::SearchResult res{};
        const auto m_t0 = std::chrono::steady_clock::now();
        if (stm_is_black) {
            if (game_time_ms > 0) {
                const int rem_ms = static_cast<int>(std::max<int64_t>(5, (rem_b_us + 999) / 1000));
                search::SearchConfig mcfg = cfg_b;
                mcfg.remaining_game_ms = rem_ms;
                search::compute_move_time_budget(rem_ms, b.empties(), mcfg.soft_time_limit_ms, mcfg.time_limit_ms, &mcfg);
                res = eng_b.search(b.P, b.O, ply, mcfg);
            } else {
                res = eng_b.search(b.P, b.O, ply, cfg_b);
            }
            const auto m_t1 = std::chrono::steady_clock::now();
            if (black_stats != nullptr) {
                black_stats->nodes     += res.nodes;
                black_stats->moves     += 1ULL;
                black_stats->depth_sum += static_cast<uint64_t>(std::max(0, res.completed_depth));
                black_stats->sec       += std::chrono::duration<double>(m_t1 - m_t0).count();
            }
            nodes_out += res.nodes;
            if (game_time_ms > 0) {
                const int64_t spent_us = std::chrono::duration_cast<std::chrono::microseconds>(
                    m_t1 - m_t0).count();
                rem_b_us -= spent_us;
                if (forfeit_on_time && rem_b_us <= 0) return -64;
                if (!forfeit_on_time) rem_b_us = std::max<int64_t>(5000, rem_b_us);
            }
        } else {
            if (game_time_ms > 0) {
                const int rem_ms = static_cast<int>(std::max<int64_t>(5, (rem_w_us + 999) / 1000));
                search::SearchConfig mcfg = cfg_w;
                mcfg.remaining_game_ms = rem_ms;
                search::compute_move_time_budget(rem_ms, b.empties(), mcfg.soft_time_limit_ms, mcfg.time_limit_ms, &mcfg);
                res = eng_w.search(b.P, b.O, ply, mcfg);
            } else {
                res = eng_w.search(b.P, b.O, ply, cfg_w);
            }
            const auto m_t1 = std::chrono::steady_clock::now();
            if (white_stats != nullptr) {
                white_stats->nodes     += res.nodes;
                white_stats->moves     += 1ULL;
                white_stats->depth_sum += static_cast<uint64_t>(std::max(0, res.completed_depth));
                white_stats->sec       += std::chrono::duration<double>(m_t1 - m_t0).count();
            }
            nodes_out += res.nodes;
            if (game_time_ms > 0) {
                const int64_t spent_us = std::chrono::duration_cast<std::chrono::microseconds>(
                    m_t1 - m_t0).count();
                rem_w_us -= spent_us;
                if (forfeit_on_time && rem_w_us <= 0) return +64;
                if (!forfeit_on_time) rem_w_us = std::max<int64_t>(5000, rem_w_us);
            }
        }

        int sq = res.best_move;
        if (sq < 0 || sq >= 64 || !((m >> sq) & 1ULL)) {
            sq = bb::ctz(m);
        }
        b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
        stm_is_black = !stm_is_black;
        ++ply;
    }

    // Disc diff from Black's perspective
    return stm_is_black ? final_disc_diff(b.P, b.O) : final_disc_diff(b.O, b.P);
}

template <typename EvalBlack, typename EvalWhite>
inline int play_single_arena_game(search::SearchEngine<EvalBlack>& eng_b,
                                  search::SearchEngine<EvalWhite>& eng_w,
                                  const XotOpening& op,
                                  const search::SearchConfig& cfg,
                                  uint64_t& nodes_out) {
    return play_single_arena_game(eng_b, eng_w, op, cfg, cfg, nodes_out);
}

template <typename CandEval, typename BaseEval>
inline ArenaResult run_xot_arena(const CandEval& cand_eval,
                                 const search::MpcTable* cand_mpc,
                                 const BaseEval& base_eval,
                                 const search::MpcTable* base_mpc,
                                 const std::vector<XotOpening>& openings,
                                 const ArenaConfig& cfg) {
    ArenaResult result(cfg.sprt);
    if (openings.empty() || cfg.sprt.max_games <= 0) return result;

    const int max_pairs = (cfg.sprt.max_games + 1) / 2;
    const auto t0 = std::chrono::steady_clock::now();

    auto make_side_cfg = [&](int threads, bool is_cand, const search::MpcTable* mpc_p) {
        search::SearchConfig scfg{};
        scfg.max_depth             = cfg.depth;
        scfg.time_limit_ms         = cfg.time_limit_ms;
        scfg.endgame_exact_empties  = cfg.endgame_empties;
        scfg.endgame_wld_empties    = is_cand ? cfg.cand_endgame_wld_empties : cfg.base_endgame_wld_empties;
        const int side_eg_mpc = is_cand ? cfg.cand_endgame_mpc_empties : cfg.base_endgame_mpc_empties;
        scfg.endgame_mpc_empties    = (side_eg_mpc >= 0) ? side_eg_mpc : cfg.endgame_mpc_empties;
        scfg.endgame_mpc_t          = cfg.endgame_mpc_t;
        scfg.endgame_mpc_leaf_exact = cfg.endgame_mpc_leaf_exact;
        scfg.num_threads            = threads;
        scfg.mpc_enabled           = cfg.mpc_enabled && (mpc_p != nullptr);
        scfg.mpc_dyn_t             = cfg.mpc_dyn_t;
        scfg.mpc_t_base            = cfg.mpc_t_base;
        scfg.multi_stage_mpc       = is_cand ? cfg.cand_multi_stage_mpc : cfg.base_multi_stage_mpc;
        scfg.static_mpc            = is_cand ? cfg.cand_static_mpc : cfg.base_static_mpc;
        scfg.fast_gate             = is_cand ? cfg.cand_fast_gate : cfg.base_fast_gate;
        const float side_fg_mult = is_cand ? cfg.cand_fast_gate_mult : cfg.base_fast_gate_mult;
        scfg.fast_gate_mult        = (side_fg_mult >= 0.0f) ? side_fg_mult : cfg.fast_gate_mult;
        scfg.fast_move_order       = is_cand ? cfg.cand_fast_move_order : cfg.base_fast_move_order;
        scfg.midgame_lmr_v2        = is_cand ? cfg.cand_midgame_lmr_v2 : cfg.base_midgame_lmr_v2;
        scfg.endgame_ladder        = is_cand ? cfg.cand_endgame_ladder : cfg.base_endgame_ladder;
        scfg.eg_wld_first          = is_cand ? cfg.cand_eg_wld_first : cfg.base_eg_wld_first;
        scfg.cut_asym_mpc          = is_cand ? cfg.cand_cut_asym_mpc : cfg.base_cut_asym_mpc;
        scfg.cut_mpc_t_delta       = cfg.cut_mpc_t_delta;
        scfg.mid_iir               = is_cand ? cfg.cand_mid_iir : cfg.base_mid_iir;
        scfg.iir_min_depth         = cfg.iir_min_depth;
        scfg.mid_multicut          = is_cand ? cfg.cand_mid_multicut : cfg.base_mid_multicut;
        scfg.multicut_m            = cfg.multicut_m;
        scfg.multicut_c            = cfg.multicut_c;
        scfg.disable_lmr           = is_cand ? cfg.cand_disable_lmr : cfg.base_disable_lmr;
        scfg.mpc_no_recursive      = is_cand ? cfg.cand_mpc_no_recursive : cfg.base_mpc_no_recursive;
        scfg.mid_mpc_recursive      = is_cand ? cfg.cand_mid_mpc_recursive : cfg.base_mid_mpc_recursive;
        scfg.d1_skip_moves_empties  = cfg.d1_skip_moves_empties;
        scfg.d2_tt_probe            = cfg.d2_tt_probe;
        scfg.static_mpc_d2_t_offset = cfg.static_mpc_d2_t_offset;
        scfg.mid_mpc_d3             = cfg.mid_mpc_d3;
        scfg.mo_1ply_top_k          = cfg.mo_1ply_top_k;
        scfg.etc_min_depth          = cfg.etc_min_depth;
        scfg.use_corr_hist          = is_cand ? cfg.cand_use_corr_hist : cfg.base_use_corr_hist;
        scfg.corr_hist_scale        = cfg.corr_hist_scale;
        scfg.mpc_tt_store           = is_cand ? cfg.cand_mpc_tt_store : cfg.base_mpc_tt_store;
        scfg.use_ua_mpc             = is_cand ? cfg.cand_use_ua_mpc : cfg.base_use_ua_mpc;
        scfg.ua_mpc_strength        = cfg.ua_mpc_strength;
        const std::string& pfile = is_cand ? cfg.cand_params_file : cfg.base_params_file;
        if (!pfile.empty()) {
            (void)search::load_search_params_file(pfile, scfg);
        }
        return scfg;
    };

    if (cfg.smp) {
        search::TranspositionTable tt_c(cfg.tt_mb);
        search::TranspositionTable tt_b(cfg.tt_mb);
        search::SearchEngine<CandEval> eng_c(tt_c, cand_mpc, cand_eval);
        search::SearchEngine<BaseEval> eng_b(tt_b, base_mpc, base_eval);
        eng_c.set_endgame_mo(cfg.cand_mo_eval);
        eng_b.set_endgame_mo(cfg.base_mo_eval);
        eng_c.set_midgame_mo(cfg.cand_mid_mo_eval);
        eng_b.set_midgame_mo(cfg.base_mid_mo_eval);

        const int th = std::max(1, cfg.num_threads);
        const search::SearchConfig scfg_c = make_side_cfg(th, true, cand_mpc);
        const search::SearchConfig scfg_b = make_side_cfg(th, false, base_mpc);

        for (int pid = 0; pid < max_pairs; ++pid) {
            const auto& op = openings[static_cast<size_t>(pid) % openings.size()];
            tt_c.clear();
            tt_b.clear();
            eng_c.clear_aux_tt();
            eng_b.clear_aux_tt();
            const int blk_diff1 = play_single_arena_game(
                eng_c, eng_b, op, scfg_c, scfg_b, result.total_nodes, cfg.game_time_ms,
                &result.cand_stats, &result.base_stats, cfg.forfeit_on_time
            );
            tt_c.clear();
            tt_b.clear();
            eng_c.clear_aux_tt();
            eng_b.clear_aux_tt();
            const int blk_diff2 = play_single_arena_game(
                eng_b, eng_c, op, scfg_b, scfg_c, result.total_nodes, cfg.game_time_ms,
                &result.base_stats, &result.cand_stats, cfg.forfeit_on_time
            );

            result.sprt.record_pair(blk_diff1, -blk_diff2);
            if (result.sprt.state() != SprtState::RUNNING) break;
        }
    } else {
        const int nthreads = std::max(1, std::min(cfg.num_threads, max_pairs));
        std::atomic<int> next_pair{0};
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> nodes_sum{0};
        std::mutex sprt_mtx;

        std::vector<ArenaSideStats> cand_vec(static_cast<size_t>(nthreads));
        std::vector<ArenaSideStats> base_vec(static_cast<size_t>(nthreads));
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(nthreads));
        for (int tid = 0; tid < nthreads; ++tid) {
            workers.emplace_back([&, tid]() {
                search::TranspositionTable tt_c(cfg.tt_mb);
                search::TranspositionTable tt_b(cfg.tt_mb);
                search::SearchEngine<CandEval> eng_c(tt_c, cand_mpc, cand_eval);
                search::SearchEngine<BaseEval> eng_b(tt_b, base_mpc, base_eval);
                eng_c.set_endgame_mo(cfg.cand_mo_eval);
                eng_b.set_endgame_mo(cfg.base_mo_eval);
                eng_c.set_midgame_mo(cfg.cand_mid_mo_eval);
                eng_b.set_midgame_mo(cfg.base_mid_mo_eval);

                const search::SearchConfig scfg_c = make_side_cfg(1, true, cand_mpc);
                const search::SearchConfig scfg_b = make_side_cfg(1, false, base_mpc);

                uint64_t local_nodes = 0;
                auto& cs = cand_vec[static_cast<size_t>(tid)];
                auto& bs = base_vec[static_cast<size_t>(tid)];
                while (!stop.load(std::memory_order_relaxed)) {
                    const int pid = next_pair.fetch_add(1, std::memory_order_relaxed);
                    if (pid >= max_pairs) break;
                    const auto& op = openings[static_cast<size_t>(pid) % openings.size()];
                    ArenaSideStats pair_cs{}, pair_bs{};
                    uint64_t pair_nodes = 0;
                    tt_c.clear();
                    tt_b.clear();
                    eng_c.clear_aux_tt();
                    eng_b.clear_aux_tt();
                    const int blk_diff1 = play_single_arena_game(
                        eng_c, eng_b, op, scfg_c, scfg_b, pair_nodes, cfg.game_time_ms,
                        &pair_cs, &pair_bs, cfg.forfeit_on_time
                    );
                    tt_c.clear();
                    tt_b.clear();
                    eng_c.clear_aux_tt();
                    eng_b.clear_aux_tt();
                    const int blk_diff2 = play_single_arena_game(
                        eng_b, eng_c, op, scfg_b, scfg_c, pair_nodes, cfg.game_time_ms,
                        &pair_bs, &pair_cs, cfg.forfeit_on_time
                    );

                    std::lock_guard<std::mutex> lk(sprt_mtx);
                    if (result.sprt.state() == SprtState::RUNNING) {
                        local_nodes  += pair_nodes;
                        cs.nodes     += pair_cs.nodes;
                        cs.moves     += pair_cs.moves;
                        cs.depth_sum += pair_cs.depth_sum;
                        cs.sec       += pair_cs.sec;
                        bs.nodes     += pair_bs.nodes;
                        bs.moves     += pair_bs.moves;
                        bs.depth_sum += pair_bs.depth_sum;
                        bs.sec       += pair_bs.sec;
                        result.sprt.record_pair(blk_diff1, -blk_diff2);
                        if (result.sprt.state() != SprtState::RUNNING) {
                            stop.store(true, std::memory_order_relaxed);
                        }
                    } else {
                        stop.store(true, std::memory_order_relaxed);
                    }
                }
                nodes_sum.fetch_add(local_nodes, std::memory_order_relaxed);
            });
        }
        for (auto& th : workers) th.join();
        result.total_nodes = nodes_sum.load(std::memory_order_relaxed);
        for (int tid = 0; tid < nthreads; ++tid) {
            result.cand_stats.nodes     += cand_vec[static_cast<size_t>(tid)].nodes;
            result.cand_stats.moves     += cand_vec[static_cast<size_t>(tid)].moves;
            result.cand_stats.depth_sum += cand_vec[static_cast<size_t>(tid)].depth_sum;
            result.cand_stats.sec       += cand_vec[static_cast<size_t>(tid)].sec;
            result.base_stats.nodes     += base_vec[static_cast<size_t>(tid)].nodes;
            result.base_stats.moves     += base_vec[static_cast<size_t>(tid)].moves;
            result.base_stats.depth_sum += base_vec[static_cast<size_t>(tid)].depth_sum;
            result.base_stats.sec       += base_vec[static_cast<size_t>(tid)].sec;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    result.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    result.final_state = result.sprt.state();
    return result;
}

} // namespace p2c::arena
