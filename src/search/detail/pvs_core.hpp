                    : ((alpha - min_margin >= -SCORE_MAX) && (eval_sc1 <= alpha - min_margin + gate_pad));
                if (!may_static_cut && !may_probe) {
                    pass_stage1 = false;
                } else {
                    leaf_sig_used = eval.evaluate_sigma_only(ply);
                    static_eo.sigma = leaf_sig_used;
                    compute_margins(leaf_sig_used);
                }
            }
        } else {
            if (!has_static_eval) {
                static_eo = eval.evaluate_with_moves(P, O, ply, moves);
                static_eo.score = static_cast<int16_t>(
                    apply_corr(static_eo.score, P, O, ply, empties, prev_sq, cfg, ts));
                has_static_eval = true;
            }
            leaf_sig_used = Eval::kHasSigma ? static_eo.sigma : 0u;
            compute_margins(leaf_sig_used);
            if (ua_active && !check_stage1_ua(static_cast<int>(static_eo.score), margin)) {
                pass_stage1 = false;
            }
        }

        if (!pass_stage1) return false;

        if (cfg.static_mpc && !is_eg_mpc && mpc_probe_depth == 0 && depth >= 8 && depth < empties) {
            const float s_leaf = std::max(
                s_0_to_ds,
                (leaf_sig_used > 0) ? static_cast<float>(leaf_sig_used) : mpc_->mean_leaf_sigma(ply / 10)
            );
            const float sigma_0 = std::hypot(me.sigma, s_leaf);
            const float t0 = std::max(cur_mid_t, cfg.mpc_t_base) + cfg.static_mpc_d8_t_offset;
            const int margin0 = static_cast<int>(std::ceil(t0 * sigma_0));
            const int pred0 = MpcTable::predict_score(me, static_eo.score);
            if (beta + margin0 <= SCORE_MAX && pred0 >= beta + margin0) {
                out_ret = beta;
                return true;
            }
            if (alpha - margin0 >= -SCORE_MAX && pred0 <= alpha - margin0) {
                out_ret = alpha;
                return true;
            }
        }

        if (ua_active) {
            const float ua_min = mpc_->ua_min_scale(is_eg_mpc);
            const int eval_sc_chk = static_cast<int>(static_eo.score);
            const int m_chk = static_cast<int>(std::floor(
                static_cast<float>((eval_sc_chk >= beta) ? margin_beta : margin_alpha) * ua_min));
            const bool can_cut = (eval_sc_chk >= beta)
                ? ((beta + m_chk <= SCORE_MAX) && (eval_sc_chk >= beta + m_chk - gate_pad))
                : ((alpha - m_chk >= -SCORE_MAX) && (eval_sc_chk <= alpha - m_chk + gate_pad));
            if (!can_cut) return false;

            ua_scale_used = mpc_->calc_ua_scale(
                is_eg_mpc, P, O,
                bb::popcount(moves), bb::popcount(bb::get_moves(O, P)),
                empties, static_eo.score, cfg.ua_mpc_strength);
            margin_beta  = static_cast<int>(std::ceil(static_cast<float>(margin_beta)  * ua_scale_used));
            margin_alpha = static_cast<int>(std::ceil(static_cast<float>(margin_alpha) * ua_scale_used));
            margin = std::min(margin_beta, margin_alpha);
        }

        TreeStrapCollector* const saved_ts = ts.ts_collector;
        ts.ts_collector = nullptr;
        const bool allow_rec = (!cfg.mpc_no_recursive && mpc_probe_depth == 0 &&
            (is_eg_mpc ? (ds >= 4) : (cfg.mid_mpc_recursive && ds >= 4 && empties >= depth + 3)));
        float child_t = 0.0f;
        uint8_t probe_mpc_lvl = 0;
        if (allow_rec) {
            child_t = is_eg_mpc
                ? std::min(std::max(cur_eg_t, 2.30f), cur_eg_t + cfg.eg_child_t_offset)
                : std::max(cur_mid_t + 0.55f, 1.65f);
            probe_mpc_lvl = std::min<uint8_t>(mpc_lvl, MpcTable::midgame_mpc_level_for_t(child_t));
            if (probe_mpc_lvl > 0) {
                const float sigma_in = mpc_->mid_sigma_units(ply, ds, eg_d2_shallow_depth(ds));
                const float rec_var_w = is_eg_mpc ? cfg.rec_var_w_eg : 0.25f;
                me.sigma = std::sqrt(me.sigma * me.sigma + rec_var_w * sigma_in * sigma_in);
                compute_margins(leaf_sig_used);
                if (ua_active) {
                    margin_beta  = static_cast<int>(std::ceil(static_cast<float>(margin_beta)  * ua_scale_used));
                    margin_alpha = static_cast<int>(std::ceil(static_cast<float>(margin_alpha) * ua_scale_used));
                    margin = std::min(margin_beta, margin_alpha);
                }
            }
        }
        const uint8_t next_probe_depth = static_cast<uint8_t>(mpc_probe_depth + 1);
        int mpc_ret = 0;
        bool mpc_done = false;
        const int eval_sc = static_cast<int>(static_eo.score);
        bool mpc_probed = false;

        if (eval_sc >= beta) {
            const int bound_b = beta + margin_beta;
            if (bound_b <= SCORE_MAX && eval_sc >= bound_b - gate_pad) {
                const int t_b = (me.a == 1.0f && me.b == 0.0f)
                    ? bound_b
                    : static_cast<int>(std::ceil((static_cast<float>(bound_b) - me.b) * me.inv_a));
                if (t_b <= SCORE_MAX) {
                    mpc_probed = true;
                    const int probe_b = std::clamp(t_b, -SCORE_MAX + 1, SCORE_MAX);
                    int sc;
                    if (!is_eg_mpc && ds < empties && ds <= 3 && cfg.disable_lmr &&
                        cfg.etc_min_depth > 3 && ts.corr_hist == nullptr) {
                        if (ds == 1) {
                            sc = pvs_depth1_nws(P, O, probe_b - 1, ply, empties, probe_mpc_lvl,
                                                cfg, eval, ts, MOVE_NONE, moves, next_probe_depth);
                        } else if (ds == 2) {
                            sc = pvs_depth2_nws_impl<SingleThread>(P, O, probe_b - 1, ply, empties,
                                                                   probe_mpc_lvl, cfg, eval, ts,
                                                                   MOVE_NONE, moves, next_probe_depth, key);
                        } else {
                            sc = pvs_depth3_nws_impl<SingleThread>(P, O, probe_b - 1, ply, empties,
                                                                   probe_mpc_lvl, cfg, eval, ts,
                                                                   MOVE_NONE, moves, next_probe_depth,
                                                                   child_t, key, cut_node);
                        }
                    } else {
                        sc = pvs_impl<SingleThread, false>(
                            P, O, ds, probe_b - 1, probe_b, ply, probe_mpc_lvl, cfg, eval, ts,
                            MOVE_NONE, moves, next_probe_depth, child_t, key, pre_mo3, cut_node);
                    }
                    if (std::abs(sc) >= SCORE_ABORT) {
                        mpc_ret = SCORE_ABORT;
                        mpc_done = true;
                    } else if (sc >= probe_b && MpcTable::predict_score(me, sc) >= bound_b) {
                        mpc_ret = beta;
                        mpc_done = true;
                    }
                }
            }
        } else {
            const int bound_a = alpha - margin_alpha;
            if (bound_a >= -SCORE_MAX && eval_sc <= bound_a + gate_pad) {
                const int t_a = (me.a == 1.0f && me.b == 0.0f)
                    ? bound_a
                    : static_cast<int>(std::floor((static_cast<float>(bound_a) - me.b) * me.inv_a));
                if (t_a >= -SCORE_MAX) {
                    mpc_probed = true;
                    const int probe_a = std::clamp(t_a, -SCORE_MAX, SCORE_MAX - 1);
                    int sc;
                    if (!is_eg_mpc && ds < empties && ds <= 3 && cfg.disable_lmr &&
                        cfg.etc_min_depth > 3 && ts.corr_hist == nullptr) {
                        if (ds == 1) {
                            sc = pvs_depth1_nws(P, O, probe_a, ply, empties, probe_mpc_lvl,
                                                cfg, eval, ts, MOVE_NONE, moves, next_probe_depth);
                        } else if (ds == 2) {
                            sc = pvs_depth2_nws_impl<SingleThread>(P, O, probe_a, ply, empties,
                                                                   probe_mpc_lvl, cfg, eval, ts,
                                                                   MOVE_NONE, moves, next_probe_depth, key);
                        } else {
                            sc = pvs_depth3_nws_impl<SingleThread>(P, O, probe_a, ply, empties,
                                                                   probe_mpc_lvl, cfg, eval, ts,
                                                                   MOVE_NONE, moves, next_probe_depth,
                                                                   child_t, key, cut_node);
                        }
                    } else {
                        sc = pvs_impl<SingleThread, false>(
                            P, O, ds, probe_a, probe_a + 1, ply, probe_mpc_lvl, cfg, eval, ts,
                            MOVE_NONE, moves, next_probe_depth, child_t, key, pre_mo3, cut_node);
                    }
                    if (std::abs(sc) >= SCORE_ABORT) {
                        mpc_ret = SCORE_ABORT;
                        mpc_done = true;
                    } else if (sc <= probe_a && MpcTable::predict_score(me, sc) <= bound_a) {
                        mpc_ret = alpha;
                        mpc_done = true;
                    }
                }
            }
        }

        ts.ts_collector = saved_ts;
        if (mpc_done) {
            if (std::abs(mpc_ret) < SCORE_ABORT && cfg.mpc_tt_store && mpc_probe_depth == 0 && mpc_lvl > 0) {
                const int16_t lo = (mpc_ret >= beta)
                    ? static_cast<int16_t>(std::clamp(beta, -SCORE_MAX, SCORE_MAX))
                    : static_cast<int16_t>(-SCORE_INF);
                const int16_t hi = (mpc_ret >= beta)
                    ? static_cast<int16_t>(SCORE_INF)
                    : static_cast<int16_t>(std::clamp(alpha, -SCORE_MAX, SCORE_MAX));
                tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                              lo, hi, MOVE_NONE, gen_, SingleThread, 0);
            }
            out_ret = mpc_ret;
            return true;
        }
        if (mpc_probed && (tt_m1 == MOVE_NONE || tt_m1_depth < static_cast<uint8_t>(ds))) {
            TTData ptd{};
            if (tt_probe_fast(key, ptd, SingleThread) && ptd.best_move < 64 && ((moves >> ptd.best_move) & 1ULL)) {
                tt_m1 = ptd.best_move;
                tt_m1_depth = ptd.is_exact ? 63u : ptd.depth;
            }
        }
        return false;
    }

    template <bool SingleThread>
    [[gnu::noinline]]
    bool pvs_mid_multicut(uint64_t P, uint64_t O, uint64_t all_moves, int depth, int beta,
                          int ply, uint8_t mpc_lvl, uint8_t prev_sq, float mpc_t_override,
                          uint8_t tt_m1, uint8_t tt_m2, const SearchConfig& cfg,
                          Eval& eval, detail::ThreadState& ts, int& out_ret) noexcept {
        const int mc_c = std::clamp(cfg.multicut_c, 2, 6);
        const int mc_m = std::max(mc_c, std::clamp(cfg.multicut_m, 2, 12));
        if (bb::popcount(all_moves) < mc_c) return false;
        constexpr int kMcR = 2;
        const int d_mc = depth - 1 - kMcR;
        struct McMove {
            uint64_t fl;
            uint64_t c_moves;
            int      ord;
            uint8_t  sq;
        };
        McMove mc_list[MAX_MOVES];
        int mc_n = 0;
        const bb::FlipContextHybrid fctx(P, O);
        const uint8_t k0 = ts.killers[ply & 63][0];
        const uint8_t k1 = ts.killers[ply & 63][1];
        const uint8_t cm = (prev_sq < 64) ? ts.countermoves[ply & 1][prev_sq] : MOVE_NONE;
        const int cmh_q4 = (cfg.cmh_scale > 0.0f && prev_sq < 64)
            ? static_cast<int>(std::lround(static_cast<double>(cfg.cmh_scale) * 16.0)) : 0;
        uint64_t m = all_moves;
        while (m) {
            const int sq = bb::ctz(m);
            m &= (m - 1ULL);
            const uint64_t fl = fctx.calc_flip_unchecked(sq);
            const uint64_t cP = O ^ fl;
            if (cP == 0ULL) {
                out_ret = SCORE_MAX;
                return true;
            }
            const uint64_t cO = P ^ fl ^ (1ULL << sq);
            const uint64_t c_moves = bb::get_moves(cP, cO);
            int ord;
            if (sq == tt_m1) {
                ord = (1 << 30);
            } else if (sq == tt_m2) {
                ord = (1 << 29);
            } else {
                const int opp_wmob = bb::popcount(c_moves) + bb::popcount_corners(c_moves);
                const int kc_bonus = (sq == k0) ? 48 : ((sq == k1) ? 32 : ((sq == cm) ? 24 : 0));
                const int cmh_val = (cmh_q4 > 0)
                    ? ((static_cast<int>(ts.cmh[ply & 1][prev_sq][sq]) * cmh_q4) >> 4) : 0;
                ord = ts.history[ply & 1][sq] + detail::STATIC_SQ_BONUS[sq]
                    - opp_wmob * 16 + kc_bonus + cmh_val;
            }
            mc_list[mc_n++] = McMove{fl, c_moves, ord, static_cast<uint8_t>(sq)};
        }
        const int mc_limit = std::min(mc_n, mc_m);
        int cut_cnt = 0;
        for (int i = 0; i < mc_limit; ++i) {
            if (cut_cnt + (mc_limit - i) < mc_c) break;
            int best_j = i;
            for (int j = i + 1; j < mc_n; ++j) {
                if (mc_list[j].ord > mc_list[best_j].ord) best_j = j;
            }
            if (best_j != i) std::swap(mc_list[i], mc_list[best_j]);
            const auto& mv = mc_list[i];
            const uint64_t cP = O ^ mv.fl;
            const uint64_t cO = P ^ mv.fl ^ (1ULL << mv.sq);
            if constexpr (Eval::kIncremental) {
                eval.make_move(P, O, mv.sq, mv.fl);
            }
            const int sc_raw = pvs_impl<SingleThread, false>(
                cP, cO, d_mc, -beta, -beta + 1, ply + 1, mpc_lvl,
                cfg, eval, ts, mv.sq, mv.c_moves, /*mpc_probe_depth=*/1,
                mpc_t_override, 0ULL, nullptr, false);
            if constexpr (Eval::kIncremental) {
                eval.unmake_move(P, O, mv.sq, mv.fl);
            }
            if (std::abs(sc_raw) >= SCORE_ABORT) {
                out_ret = SCORE_ABORT;
                return true;
            }
            if (-sc_raw >= beta) {
                if (++cut_cnt >= mc_c) {
                    out_ret = beta;
                    return true;
                }
            }
        }
        return false;
    }

    template <bool SingleThread>
    [[gnu::noinline]]
    int pvs_d4_to_d3(uint64_t P, uint64_t O, int sq, uint64_t fl,
                     uint64_t c_moves, uint64_t child_key, int alpha, int ply, int empties,
                     uint8_t mpc_lvl, uint8_t mpc_probe_depth, float mpc_t_override,
                     bool cut_node, const SearchConfig& cfg, Eval& eval,
                     detail::ThreadState& ts) noexcept {
        const uint8_t sq8 = static_cast<uint8_t>(sq);
        const uint64_t cP = O ^ fl;
        const uint64_t cO = P ^ fl ^ (1ULL << sq);
        const int child_alpha = -alpha - 1;
        const int child_beta  = -alpha;
        const int child_empties = empties - 1;
        bool child_tt_hit = false;
        int child_tt_sc = 0;
        uint8_t c_tt_m1 = MOVE_NONE, c_tt_m2 = MOVE_NONE, c_tt_m1_depth = 0;
        const bool probe_d3 = (c_moves != 0ULL);
        if (probe_d3) {
            TTData ctd{};
            if (tt_probe_fast(child_key, ctd, SingleThread)) {
                c_tt_m1 = ctd.best_move;
                c_tt_m2 = ctd.second_move;
                if (c_tt_m1 < 64) {
                    c_tt_m1_depth = ctd.is_exact ? 63u : ctd.depth;
                }
                if (ctd.is_exact && ctd.mpc_level == 0 && ctd.depth >= child_empties) {
                    const int lo = (ctd.score_lo <= -SCORE_INF) ? -SCORE_INF : static_cast<int>(ctd.score_lo) * SCORE_UNIT;
                    const int hi = (ctd.score_hi >=  SCORE_INF) ?  SCORE_INF : static_cast<int>(ctd.score_hi) * SCORE_UNIT;
                    if (lo >= child_beta)       { child_tt_hit = true; child_tt_sc = lo; }
                    else if (hi <= child_alpha) { child_tt_hit = true; child_tt_sc = hi; }
                    else if (lo == hi)          { child_tt_hit = true; child_tt_sc = lo; }
                } else if (!ctd.is_exact && ctd.depth >= 3 && ctd.mpc_level <= mpc_lvl) {
                    if (ctd.score_lo >= child_beta)                                    { child_tt_hit = true; child_tt_sc = ctd.score_lo; }
                    else if (ctd.score_hi <= child_alpha)                              { child_tt_hit = true; child_tt_sc = ctd.score_hi; }
                    else if (ctd.mpc_level == mpc_lvl && ctd.score_lo == ctd.score_hi) { child_tt_hit = true; child_tt_sc = ctd.score_lo; }
                }
            }
        }
        if (child_tt_hit) {
            ++ts.nodes;
            if (check_abort_fast(ts.abort, ts.nodes)) {
                return SCORE_ABORT;
            }
            return -child_tt_sc;
        }
        if constexpr (Eval::kIncremental) {
            eval.make_move(P, O, sq, fl);
        }
        const int sc = pvs_depth3_nws_impl<SingleThread>(
            cP, cO, child_alpha, ply + 1, child_empties, mpc_lvl, cfg, eval, ts,
            sq8, c_moves, mpc_probe_depth, mpc_t_override, child_key, !cut_node,
            probe_d3, c_tt_m1, c_tt_m2, c_tt_m1_depth);
        if constexpr (Eval::kIncremental) {
            eval.unmake_move(P, O, sq, fl);
        }
        if (std::abs(sc) >= SCORE_ABORT) {
            return SCORE_ABORT;
        }
        return -sc;
    }

    template <bool SingleThread>
    [[gnu::noinline]]
    int pvs_d3_to_d2_rare(uint64_t P, uint64_t O, int sq, uint64_t fl,
                          uint64_t c_moves, uint64_t child_key, int alpha, int ply, int empties,
                          uint8_t mpc_lvl, uint8_t mpc_probe_depth, const SearchConfig& cfg,
                          Eval& eval, detail::ThreadState& ts) noexcept {
        const uint8_t sq8 = static_cast<uint8_t>(sq);
        const uint64_t cP = O ^ fl;
        const uint64_t cO = P ^ fl ^ (1ULL << sq);
        const int child_alpha = -alpha - 1;
        const int child_beta  = -alpha;
        const int child_empties = empties - 1;
        bool child_tt_hit = false;
        int child_tt_sc = 0;
        uint8_t c_tt_m1 = MOVE_NONE, c_tt_m2 = MOVE_NONE;
        const bool pre_d2_probe = (cfg.d2_tt_probe && c_moves != 0ULL);
        if (pre_d2_probe) {
            TTData ctd{};
            if (tt_probe_fast(child_key, ctd, SingleThread)) {
                c_tt_m1 = ctd.best_move;
                c_tt_m2 = ctd.second_move;
                if (ctd.is_exact && ctd.mpc_level == 0 && ctd.depth >= child_empties) {
                    const int lo = (ctd.score_lo <= -SCORE_INF) ? -SCORE_INF : static_cast<int>(ctd.score_lo) * SCORE_UNIT;
                    const int hi = (ctd.score_hi >=  SCORE_INF) ?  SCORE_INF : static_cast<int>(ctd.score_hi) * SCORE_UNIT;
                    if (lo >= child_beta)       { child_tt_hit = true; child_tt_sc = lo; }
                    else if (hi <= child_alpha) { child_tt_hit = true; child_tt_sc = hi; }
                    else if (lo == hi)          { child_tt_hit = true; child_tt_sc = lo; }
                } else if (!ctd.is_exact && ctd.depth >= 2 && ctd.mpc_level <= mpc_lvl) {
                    if (ctd.score_lo >= child_beta)                                    { child_tt_hit = true; child_tt_sc = ctd.score_lo; }
                    else if (ctd.score_hi <= child_alpha)                              { child_tt_hit = true; child_tt_sc = ctd.score_hi; }
                    else if (ctd.mpc_level == mpc_lvl && ctd.score_lo == ctd.score_hi) { child_tt_hit = true; child_tt_sc = ctd.score_lo; }
                }
            }
        }
        if (child_tt_hit) {
            ++ts.nodes;
            if (check_abort_fast(ts.abort, ts.nodes)) {
                return SCORE_ABORT;
            }
            return -child_tt_sc;
        }
        if constexpr (Eval::kIncremental) {
            eval.make_move(P, O, sq, fl);
        }
        const int sc = pvs_depth2_nws_impl<SingleThread>(
            cP, cO, child_alpha, ply + 1, child_empties, mpc_lvl, cfg, eval, ts,
            sq8, c_moves, mpc_probe_depth, child_key, pre_d2_probe, c_tt_m1, c_tt_m2);
        if constexpr (Eval::kIncremental) {
            eval.unmake_move(P, O, sq, fl);
        }
        if (std::abs(sc) >= SCORE_ABORT) {
            return SCORE_ABORT;
        }
        return -sc;
    }

    template <bool SingleThread>
    [[gnu::noinline]]
    bool pvs_pv_iid(uint64_t P, uint64_t O, int depth, int alpha, int beta, int ply,
                    uint8_t mpc_lvl, uint8_t prev_sq, uint64_t moves,
                    uint8_t mpc_probe_depth, float mpc_t_override, uint64_t key,
                    const eval::EndgameMoEval::MoState3* pre_mo3,
                    const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                    uint8_t& tt_m1, uint8_t& tt_m2) noexcept {
        const int d_iid = std::max(4, depth - 4);
        const int iid_sc = pvs_impl<SingleThread, true>(
            P, O, d_iid, alpha, beta, ply, mpc_lvl, cfg, eval, ts,
            prev_sq, moves, mpc_probe_depth, mpc_t_override, key, pre_mo3, false);
        if (std::abs(iid_sc) >= SCORE_ABORT) return false;
        TTData itd{};
        if (pv_tt_probe_fast(key, itd, SingleThread) && itd.best_move < 64 && ((moves >> itd.best_move) & 1ULL)) {
            tt_m1 = itd.best_move;
            if (itd.second_move < 64 && itd.second_move != tt_m1 && ((moves >> itd.second_move) & 1ULL)) {
                tt_m2 = itd.second_move;
            }
        } else if (tt_probe_fast(key, itd, SingleThread) && itd.best_move < 64 && ((moves >> itd.best_move) & 1ULL)) {
            tt_m1 = itd.best_move;
            if (itd.second_move < 64 && itd.second_move != tt_m1 && ((moves >> itd.second_move) & 1ULL)) {
                tt_m2 = itd.second_move;
            }
        }
        return true;
    }

    [[gnu::noinline]]
    void pvs_update_corr_and_ts(uint64_t P, uint64_t O, uint64_t key, uint64_t all_moves,
                                int depth, int best, int a0, int b0, int ply, int empties,
                                uint8_t prev_sq, uint8_t mpc_probe_depth,
                                bool has_static_eval, eval::EvalOutput static_eo,
                                const SearchConfig& cfg, const Eval& eval,
                                detail::ThreadState& ts) const noexcept {
        if (ts.corr_hist != nullptr && mpc_probe_depth == 0 && depth >= 3 &&
            std::abs(best) < SCORE_MAX - 128) {
            const int corr_static = has_static_eval
                ? static_cast<int>(static_eo.score)
                : apply_corr(eval_static_score_only(eval, P, O, ply, all_moves),
                             P, O, ply, empties, prev_sq, cfg, ts);
            const bool bound_ok = (best > a0 && best < b0) ||
                                  (best >= b0 && best > corr_static) ||
                                  (best <= a0 && best < corr_static);
            if (bound_ok) {
                ts.corr_hist->update(P, O, ply, empties, prev_sq, depth, best - corr_static);
            }
        }
        if (ts.ts_collector != nullptr && depth >= ts.ts_collector->min_depth &&
            std::abs(best) < SCORE_MAX) {
            ts.ts_collector->record(key, P, O, best, a0, b0, ply, depth);
        }
    }

    template <bool SingleThread, bool IsPV>
    [[gnu::noinline]]
    int pvs_pass_node(uint64_t P, uint64_t O, int depth, int alpha, int beta,
                      int ply, uint8_t mpc_lvl, const SearchConfig& cfg, Eval& eval,
                      detail::ThreadState& ts, uint8_t mpc_probe_depth, float mpc_t_override,
                      const eval::EndgameMoEval::MoState3* pre_mo3, bool cut_node) noexcept {
        const uint64_t opp_moves = bb::get_moves(O, P);
        if (opp_moves == 0ULL) {
            return final_disc_diff(P, O) * SCORE_UNIT;
        }
        if constexpr (Eval::kIncremental) {
            eval.make_pass();
        }
        eval::EndgameMoEval::MoState3 pass_mo3{};
        const eval::EndgameMoEval::MoState3* pass_mo3_ptr = nullptr;
        if (pre_mo3 != nullptr) {
            pass_mo3 = eval::EndgameMoEval::invert_v3(*pre_mo3);
            pass_mo3_ptr = &pass_mo3;
        }
        const int sc = pvs_impl<SingleThread, IsPV>(
            O, P, depth, -beta, -alpha, ply, mpc_lvl, cfg, eval, ts,
            MOVE_NONE, opp_moves, mpc_probe_depth, mpc_t_override, 0ULL, pass_mo3_ptr,
            IsPV ? false : !cut_node);
        if constexpr (Eval::kIncremental) {
            eval.unmake_pass();
        }
        if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
        return -sc;
    }

    template <bool SingleThread>
    [[gnu::noinline]]
    int pvs_lmr_nws_child(uint64_t P, uint64_t O, uint64_t all_moves, uint64_t cP, uint64_t cO,
                          int depth, int alpha, int ply, int empties, int move_index,
                          uint8_t mpc_lvl, uint8_t prev_sq, uint8_t sq8, uint64_t c_moves,
                          uint8_t mpc_probe_depth, float mpc_t_override, uint64_t child_key,
                          const eval::EndgameMoEval::MoState3* child_mo3_ptr, bool cut_node,
                          const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                          eval::EvalOutput& static_eo, bool& has_static_eval) noexcept {
        int red = 0;
        if (mpc_lvl > 0 && mpc_probe_depth == 0 && depth < empties && move_index >= 3 && depth >= 3) {
            if (!has_static_eval) {
                static_eo = eval.evaluate_with_moves(P, O, ply, all_moves);
                static_eo.score = static_cast<int16_t>(
                    apply_corr(static_eo.score, P, O, ply, empties, prev_sq, cfg, ts));
                has_static_eval = true;
            }
            const int gap = alpha - static_cast<int>(static_eo.score);
            if (cfg.midgame_lmr_v2) {
                if (move_index >= 10 && depth >= 7 && gap > 1024) red = 3;
                else if (move_index >= 6 && depth >= 5 && gap > 768) red = 2;
                else if (gap > 512) red = 1;
            } else if (gap > 512) {
                red = 1;
            }
        }
        const int red_depth = (red > 0) ? std::max(1, depth - 1 - red) : (depth - 1);
        int sc = pvs_impl<SingleThread, false>(
            cP, cO, red_depth, -alpha - 1, -alpha, ply + 1, mpc_lvl, cfg, eval, ts,
            sq8, c_moves, mpc_probe_depth, mpc_t_override, child_key, child_mo3_ptr, !cut_node);
        if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
        sc = -sc;
        if (__builtin_expect(red > 0 && sc > alpha, 0)) {
            sc = pvs_impl<SingleThread, false>(
                cP, cO, depth - 1, -alpha - 1, -alpha, ply + 1, mpc_lvl, cfg, eval, ts,
                sq8, c_moves, mpc_probe_depth, mpc_t_override, child_key, child_mo3_ptr, !cut_node);
            if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
            sc = -sc;
        }
        return sc;
    }

    template <bool SingleThread, bool IsPV>
    int pvs_impl(uint64_t P, uint64_t O, int depth, int alpha, int beta,
                 int ply, uint8_t mpc_lvl,
                 const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                 uint8_t prev_sq = MOVE_NONE, uint64_t pre_moves = ~0ULL,
                 uint8_t mpc_probe_depth = 0, float mpc_t_override = 0.0f,
                 uint64_t pre_key = 0ULL,
                 const eval::EndgameMoEval::MoState3* pre_mo3 = nullptr,
                 bool cut_node = false) noexcept {
        const uint64_t nodes_before = ts.nodes;
        ++ts.nodes;
        if (check_abort_fast(ts.abort, ts.nodes)) return SCORE_ABORT;

        const int empties = 64 - bb::popcount(P | O);
        if (__builtin_expect(empties == 0, 0)) {
            return final_disc_diff(P, O) * SCORE_UNIT;
        }
        if (__builtin_expect(empties == 1 && depth >= 1 && ts.ts_collector == nullptr, 0)) {
            return detail::solve_1_exact(P, bb::ctz(~(P | O)), ts.nodes) * SCORE_UNIT;
        }
        if (__builtin_expect(empties == 2 && depth >= 2 && ts.ts_collector == nullptr, 0)) {
            const uint64_t emp = ~(P | O);
            const int s0 = bb::ctz(emp);
            const int s1 = bb::ctz(emp & (emp - 1ULL));
            const int a_eg = std::clamp(floor_div128(alpha), -64, 64);
            const int b_eg = std::clamp(ceil_div128(beta), -64, 64);
            if constexpr (!IsPV) {
                if (beta == alpha + 1) {
                    return -detail::last2_nws(P, O, -b_eg, s0, s1, ts.nodes) * SCORE_UNIT;
                }
            }
            return -detail::last2_min(P, O, -b_eg, -a_eg, s0, s1, false, ts.nodes) * SCORE_UNIT;
        }

        const bool eg_mpc_active = (mpc_lvl > 0 && cfg.mpc_enabled && mpc_ != nullptr &&
                                    cfg.endgame_mpc_empties > 0 && mpc_->has_eg_entries());
        const int eg_handoff = eg_mpc_active
            ? ((cfg.endgame_exact_empties > 0)
                   ? std::min(cfg.endgame_exact_empties, cfg.endgame_mpc_leaf_exact)
                   : cfg.endgame_mpc_leaf_exact)
            : cfg.endgame_exact_empties;

        // Exact endgame handoff with safe floor_div128 / ceil_div128 window conversion
        if (__builtin_expect(empties <= eg_handoff && depth >= empties, 0)) {
            return pvs_exact_handoff<SingleThread>(P, O, alpha, beta, empties, pre_moves, eg_mpc_active, ts);
        }

        // Sound O(1) stability cutoff during full-to-endgame search
        if (__builtin_expect(depth >= empties && empties <= MpcTable::kEgMpcMaxEmpties &&
                             std::abs(alpha) <= SCORE_MAX && std::abs(beta) <= SCORE_MAX, 0)) {
            const int a_eg = std::clamp(floor_div128(alpha), -64, 64);
            const int b_eg = std::clamp(ceil_div128(beta), -64, 64);
            int stab_sc = 0;
            if (stability_cutoff(P, O, a_eg, b_eg, empties, stab_sc)) {
                return stab_sc * SCORE_UNIT;
            }
        }

        if constexpr (!IsPV) {
            if (beta == alpha + 1 && depth < empties && ts.ts_collector == nullptr) {
                if (depth == 1) {
                    --ts.nodes;
                    return pvs_depth1_nws(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                          prev_sq, pre_moves, mpc_probe_depth);
                }
                if (depth == 2) {
                    --ts.nodes;
                    return pvs_depth2_nws_impl<SingleThread>(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                                             prev_sq, pre_moves, mpc_probe_depth, pre_key);
                }
                if (depth == 3 && cfg.disable_lmr && cfg.etc_min_depth > 3 && ts.corr_hist == nullptr) {
                    --ts.nodes;
                    return pvs_depth3_nws_impl<SingleThread>(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                                             prev_sq, pre_moves, mpc_probe_depth, mpc_t_override, pre_key, cut_node);
                }
            }
        }

        if (__builtin_expect(depth <= 0, 0)) {
            const uint64_t moves = (pre_moves != ~0ULL) ? pre_moves : bb::get_moves(P, O);
            if (moves == 0ULL) {
                return pvs_pass_node<SingleThread, IsPV>(
                    P, O, depth, alpha, beta, ply, mpc_lvl, cfg, eval, ts,
                    mpc_probe_depth, mpc_t_override, pre_mo3, cut_node);
            }
            return pvs_leaf_eval(P, O, moves, alpha, beta, ply, empties, IsPV, mpc_lvl,
                                 prev_sq, mpc_probe_depth, cfg, eval, ts);
        }

        const uint64_t key = (pre_key != 0ULL) ? pre_key : hash_board(P, O);
        TTData td{};
        uint8_t tt_m1 = MOVE_NONE;
        uint8_t tt_m2 = MOVE_NONE;
        uint8_t tt_m1_depth = 0;

        if (pre_moves != 0ULL) {
            if constexpr (IsPV) {
                if (depth >= 2) {
                    TTData pv_td{};
                    if (pv_tt_probe_fast(key, pv_td, SingleThread)) {
                        tt_m1 = pv_td.best_move;
                        tt_m2 = pv_td.second_move;
                        if (tt_m1 < 64) {
                            tt_m1_depth = pv_td.is_exact ? 63u : pv_td.depth;
                        }
                    }
                }
            }

            if (tt_probe_fast(key, td, SingleThread)) {
                if (tt_m1 == MOVE_NONE) {
                    tt_m1 = td.best_move;
                    tt_m2 = td.second_move;
                    if (tt_m1 < 64) {
                        tt_m1_depth = td.is_exact ? 63u : td.depth;
                    }
                } else if (tt_m2 == MOVE_NONE) {
                    if (td.best_move < 64 && td.best_move != tt_m1) {
                        tt_m2 = td.best_move;
                    } else if (td.second_move < 64 && td.second_move != tt_m1) {
                        tt_m2 = td.second_move;
                    }
                }
                if constexpr (!IsPV) {
                    if (td.is_exact && td.mpc_level == 0 && td.depth >= empties) {
                        int lo = (td.score_lo <= -SCORE_INF) ? -SCORE_INF : static_cast<int>(td.score_lo) * SCORE_UNIT;
                        int hi = (td.score_hi >=  SCORE_INF) ?  SCORE_INF : static_cast<int>(td.score_hi) * SCORE_UNIT;
                        if (lo >= beta) return lo;
                        if (hi <= alpha) return hi;
                        if (lo == hi) return lo;
                        if (lo > alpha) alpha = lo;
                        if (hi < beta) beta = hi;
                        if (alpha >= beta) return lo;
                    } else if (!td.is_exact && td.depth >= depth && td.mpc_level <= mpc_lvl) {
                        if (td.score_lo >= beta) return td.score_lo;
                        if (td.score_hi <= alpha) return td.score_hi;
                        if (td.mpc_level == mpc_lvl) {
                            if (td.score_lo == td.score_hi) return td.score_lo;
                            if (td.score_lo > alpha) alpha = td.score_lo;
                            if (td.score_hi < beta) beta = td.score_hi;
                            if (alpha >= beta) return td.score_lo;
                        }
                    }
                }
            }
        }

        uint64_t moves = (pre_moves != ~0ULL) ? pre_moves : bb::get_moves(P, O);
        if (__builtin_expect(moves == 0ULL, 0)) {
            return pvs_pass_node<SingleThread, IsPV>(
                P, O, depth, alpha, beta, ply, mpc_lvl, cfg, eval, ts,
                mpc_probe_depth, mpc_t_override, pre_mo3, cut_node);
        }
        const uint64_t all_moves = moves;

        // E37-C: Midgame Internal Iterative Reductions (IIR) on PV/Cut-node without valid TT move
        bool iir_applied = false;
        const bool has_valid_tt_m1 = (tt_m1 < 64 && ((all_moves >> tt_m1) & 1ULL) != 0ULL);
        if (cfg.mid_iir && !has_valid_tt_m1 && (IsPV || cut_node) &&
            depth >= cfg.iir_min_depth && depth < empties && empties >= 24 &&
            mpc_probe_depth == 0 && ts.ts_collector == nullptr) {
            depth -= 1;
            iir_applied = true;
        }

        // Precompute & prefetch tt_m1 child key before MPC/IID so DRAM TT latency overlaps static eval
        uint8_t  pre_tt_m1_sq  = MOVE_NONE;
        uint64_t pre_tt_m1_fl  = 0ULL;
        uint64_t pre_tt_m1_cP  = 0ULL;
        uint64_t pre_tt_m1_cO  = 0ULL;
        uint64_t pre_tt_m1_key = 0ULL;
        if (has_valid_tt_m1 && depth >= 2 && (empties - 1 > eg_handoff || depth - 1 < empties - 1)) {
            pre_tt_m1_sq  = tt_m1;
            pre_tt_m1_fl  = bb::calc_flip_unchecked(P, O, tt_m1);
            pre_tt_m1_cP  = O ^ pre_tt_m1_fl;
            pre_tt_m1_cO  = P ^ pre_tt_m1_fl ^ (1ULL << tt_m1);
            pre_tt_m1_key = hash_board(pre_tt_m1_cP, pre_tt_m1_cO);
            tt_.prefetch(pre_tt_m1_key);
        }

        eval::EvalOutput static_eo{0, 0};
        bool has_static_eval = false;

        if constexpr (!IsPV) {
            if (mpc_lvl > 0 && cfg.mpc_enabled && mpc_ != nullptr &&
                std::abs(alpha) < SCORE_MAX && std::abs(beta) < SCORE_MAX) {
                int mpc_ret = 0;
                if (pvs_try_mpc<SingleThread>(P, O, moves, key, depth, alpha, beta, ply, empties,
                                              mpc_lvl, prev_sq, mpc_probe_depth, mpc_t_override,
                                              pre_mo3, cut_node, cfg, eval, ts, static_eo,
                                              has_static_eval, tt_m1, tt_m1_depth, mpc_ret)) {
                    return mpc_ret;
                }
            }

            if (__builtin_expect(cfg.mid_multicut, 0) && cut_node && beta == alpha + 1 &&
                mpc_probe_depth == 0 && depth >= 6 && depth < empties && empties >= 24 &&
                std::abs(beta) < SCORE_MAX - 128 && ts.ts_collector == nullptr &&
                (!has_static_eval || static_cast<int>(static_eo.score) >= beta - 384)) {
                int mc_ret = 0;
                if (pvs_mid_multicut<SingleThread>(P, O, all_moves, depth, beta, ply, mpc_lvl,
                                                   prev_sq, mpc_t_override, tt_m1, tt_m2,
                                                   cfg, eval, ts, mc_ret)) {
                    return mc_ret;
                }
            }
        }

        const int a0 = alpha;
        const int b0 = beta;
        int best = -SCORE_INF;
        uint8_t best_sq = MOVE_NONE;
        int move_index = 0;

        const bool eg_mo3_avail  = (mo_eval_ != nullptr && mo_eval_->loaded && mo_eval_->is_v3());
        const bool mid_mo3_avail = (mid_mo_eval_ != nullptr && mid_mo_eval_->is_valid());
        const bool need_mo3_here = (depth >= empties) ? eg_mo3_avail : mid_mo3_avail;
        const bool child_terminal_1_2 = (empties - 1 <= 2 && depth - 1 >= empties - 1 && ts.ts_collector == nullptr);
        const bool child_needs_mo3 = !child_terminal_1_2 && need_mo3_here && (depth >= 5);
        eval::EndgameMoEval::MoState3 inv_mo3{};
        bool has_inv_mo3 = false;

        uint64_t failed_mask = 0ULL;
        int num_failed = 0;

        // E13-B: PV-only lightweight IID (parity-preserving d_iid = max(4, depth - 4))
        if constexpr (IsPV) {
            if (!iir_applied && depth >= 8 && depth < empties && tt_m1 == MOVE_NONE && ts.ts_collector == nullptr) {
                if (!pvs_pv_iid<SingleThread>(P, O, depth, alpha, beta, ply, mpc_lvl, prev_sq, moves,
                                              mpc_probe_depth, mpc_t_override, key, pre_mo3, cfg, eval, ts,
                                              tt_m1, tt_m2)) {
                    return SCORE_ABORT;
                }
            }
        }

        const bool do_etc = (!IsPV && depth >= cfg.etc_min_depth && empties > eg_handoff
#if P2C_MID_ETC_NO_PROBE
                             && mpc_probe_depth == 0
#endif
                            );

        // Unified zero-closure child-move loop:
        //   phase 0: tt_m1, phase 1: tt_m2, phase 2: single-move or pvs_prepare_moves, phase 3: prepared list
        int phase = 0;
        int prep_n = 0;
        int prep_i = 0;
        bool has_child_mo3 = false;
        detail::ThreadState::PlyScratch* scratch_ptr = nullptr;
        struct ScratchDepthGuard {
            int& sd;
            bool pushed = false;
            explicit ScratchDepthGuard(int& s) noexcept : sd(s) {}
            ~ScratchDepthGuard() noexcept { if (pushed) --sd; }
        } sd_guard(ts.scratch_depth);

        const bool skip_eval_update = child_terminal_1_2 ||
                                      (depth >= empties && cfg.endgame_mpc_empties == 0 &&
                                       ts.corr_hist == nullptr &&
                                       mo_eval_ != nullptr && mo_eval_->loaded);
        for (;;) {
            int sq;
            uint64_t fl, cP, cO;
            uint64_t c_moves = ~0ULL;
            bool already_prefetched = false;
            uint64_t child_key = 0ULL;
            eval::EndgameMoEval::MoState3 child_mo3_local{};
            const eval::EndgameMoEval::MoState3* child_mo3_ptr = nullptr;

            if (phase < 2) {
                const uint8_t msq = (phase == 0) ? tt_m1 : tt_m2;
                const bool use_pre = (phase == 0 && msq == pre_tt_m1_sq && msq < 64);
                ++phase;
                if (msq >= 64 || ((moves >> msq) & 1ULL) == 0ULL) continue;
                moves &= ~(1ULL << msq);
                sq = msq;
                if (use_pre) {
                    fl = pre_tt_m1_fl;
                    cP = pre_tt_m1_cP;
                    cO = pre_tt_m1_cO;
                    child_key = pre_tt_m1_key;
                    already_prefetched = true;
                } else {
                    fl = bb::calc_flip_unchecked(P, O, sq);
                    cP = O ^ fl;
                    cO = P ^ fl ^ (1ULL << sq);
                }
            } else if (phase == 2) {
                ++phase;
                if (moves == 0ULL) break;
                if ((moves & (moves - 1ULL)) == 0ULL) {
                    sq = bb::ctz(moves);
                    moves = 0ULL;
                    fl = bb::calc_flip_unchecked(P, O, sq);
                    cP = O ^ fl;
                    if (cP == 0ULL) {
                        tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                                      static_cast<int16_t>(SCORE_MAX), static_cast<int16_t>(SCORE_INF),
                                      static_cast<uint8_t>(sq), gen_, SingleThread);
                        return SCORE_MAX;
                    }
                    cO = P ^ fl ^ (1ULL << sq);
                } else {
                    scratch_ptr = &ts.ensure_scratch(ts.scratch_depth++);
                    sd_guard.pushed = true;
                    int imm_score = 0;
                    prep_n = pvs_prepare_moves<SingleThread, IsPV>(
                        P, O, moves, key, nodes_before, depth, alpha, beta, ply, empties,
                        mpc_lvl, prev_sq, mpc_probe_depth, do_etc, child_needs_mo3,
                        has_inv_mo3, inv_mo3, pre_mo3, cfg, eval, ts, *scratch_ptr,
                        best, best_sq, move_index, has_child_mo3, imm_score);
                    if (prep_n < 0) return imm_score;
                    if (prep_n == 0) break;
                    continue;
                }
            } else {
                if (scratch_ptr == nullptr || prep_i >= prep_n) break;
                auto* const list = scratch_ptr->list;
                auto* const sort_key = scratch_ptr->sort_key;
                if (prep_i > 0) {
                    int best_idx = prep_i;
                    uint32_t best_k = static_cast<uint32_t>(sort_key[prep_i] >> 32);
                    for (int j = prep_i + 1; j < prep_n; ++j) {
                        const uint32_t cur_k = static_cast<uint32_t>(sort_key[j] >> 32);
                        if (cur_k > best_k) {
                            best_k = cur_k;
                            best_idx = j;
                        }
                    }
                    if (best_idx != prep_i) std::swap(sort_key[prep_i], sort_key[best_idx]);
                }
                const int idx = static_cast<int>(sort_key[prep_i++] & 0xFFFFFFFFULL);
                sq = list[idx].sq;
                fl = list[idx].fl;
                cP = O ^ fl;
                cO = P ^ fl ^ (1ULL << sq);
                c_moves = list[idx].c_moves;
                child_key = list[idx].key;
                already_prefetched = (child_key != 0ULL);
                if (has_child_mo3 && child_needs_mo3) {
                    child_mo3_ptr = &scratch_ptr->child_mo3[idx];
                }
            }

            const bool need_child_tt = !child_terminal_1_2 && (depth > 1 && (empties - 1 > eg_handoff || depth - 1 < empties - 1));
            if (need_child_tt && child_key == 0ULL) {
                child_key = hash_board(cP, cO);
                tt_.prefetch(child_key);
            } else if (need_child_tt && !already_prefetched) {
                tt_.prefetch(child_key);
            }
            if (child_mo3_ptr == nullptr && child_needs_mo3 &&
                (has_inv_mo3 || pre_mo3 != nullptr || phase > 2)) {
                if (!has_inv_mo3) {
                    const auto cur_mo3 = (pre_mo3 != nullptr)
                        ? *pre_mo3
                        : eval::EndgameMoEval::init_state_v3(P, O);
                    inv_mo3 = eval::EndgameMoEval::invert_v3(cur_mo3);
                    has_inv_mo3 = true;
                }
                child_mo3_local = eval::EndgameMoEval::step_from_inv_v3(inv_mo3, sq, fl);
                child_mo3_ptr = &child_mo3_local;
            }

            const uint8_t sq8 = static_cast<uint8_t>(sq);
            int sc = 0;

            if constexpr (!IsPV) {
                if (__builtin_expect(beta == alpha + 1 && depth == 3 && depth < empties &&
                    ts.ts_collector == nullptr && cfg.disable_lmr, 0)) {
                    sc = pvs_d3_to_d2_rare<SingleThread>(
                        P, O, sq, fl, c_moves, child_key, alpha, ply, empties,
                        mpc_lvl, mpc_probe_depth, cfg, eval, ts);
                    if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
                } else if (beta == alpha + 1 && depth == 4 && empties > 4 &&
                           ts.ts_collector == nullptr && cfg.disable_lmr &&
                           cfg.etc_min_depth > 3 && ts.corr_hist == nullptr) {
                    sc = pvs_d4_to_d3<SingleThread>(
                        P, O, sq, fl, c_moves, child_key, alpha, ply, empties,
                        mpc_lvl, mpc_probe_depth, mpc_t_override, cut_node, cfg, eval, ts);
                    if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
                } else {
                    if constexpr (Eval::kIncremental) {
                        if (!skip_eval_update) eval.make_move(P, O, sq, fl);
                    }
                    if (move_index == 0) {
                        sc = pvs_impl<SingleThread, false>(
                            cP, cO, depth - 1, -beta, -alpha, ply + 1, mpc_lvl, cfg, eval, ts,
                            sq8, c_moves, mpc_probe_depth, mpc_t_override, child_key, child_mo3_ptr, !cut_node);
                        if (std::abs(sc) >= SCORE_ABORT) {
                            if constexpr (Eval::kIncremental) {
                                if (!skip_eval_update) eval.unmake_move(P, O, sq, fl);
                            }
                            return SCORE_ABORT;
                        }
                        sc = -sc;
                    } else if (__builtin_expect(cfg.disable_lmr, 1)) {
                        sc = pvs_impl<SingleThread, false>(
                            cP, cO, depth - 1, -alpha - 1, -alpha, ply + 1, mpc_lvl, cfg, eval, ts,
                            sq8, c_moves, mpc_probe_depth, mpc_t_override, child_key, child_mo3_ptr, !cut_node);
                        if (std::abs(sc) >= SCORE_ABORT) {
                            if constexpr (Eval::kIncremental) {
                                if (!skip_eval_update) eval.unmake_move(P, O, sq, fl);
                            }
                            return SCORE_ABORT;
                        }
                        sc = -sc;
                    } else {
                        sc = pvs_lmr_nws_child<SingleThread>(
                            P, O, all_moves, cP, cO, depth, alpha, ply, empties, move_index,
                            mpc_lvl, prev_sq, sq8, c_moves, mpc_probe_depth, mpc_t_override,
                            child_key, child_mo3_ptr, cut_node, cfg, eval, ts,
                            static_eo, has_static_eval);
                        if (std::abs(sc) >= SCORE_ABORT) {
                            if constexpr (Eval::kIncremental) {
                                if (!skip_eval_update) eval.unmake_move(P, O, sq, fl);
                            }
                            return SCORE_ABORT;
                        }
                    }
                    if constexpr (Eval::kIncremental) {
                        if (!skip_eval_update) eval.unmake_move(P, O, sq, fl);
                    }
                }
            } else {
                if constexpr (Eval::kIncremental) {
                    if (!skip_eval_update) eval.make_move(P, O, sq, fl);
                }
                if (move_index == 0) {
                    sc = pvs_impl<SingleThread, true>(
                        cP, cO, depth - 1, -beta, -alpha, ply + 1, mpc_lvl, cfg, eval, ts,
                        sq8, c_moves, mpc_probe_depth, mpc_t_override, child_key, child_mo3_ptr, false);
                    if (std::abs(sc) >= SCORE_ABORT) {
                        if constexpr (Eval::kIncremental) {
                            if (!skip_eval_update) eval.unmake_move(P, O, sq, fl);
                        }
                        return SCORE_ABORT;
                    }
                    sc = -sc;
                } else {
                    sc = pvs_impl<SingleThread, false>(
                        cP, cO, depth - 1, -alpha - 1, -alpha, ply + 1, mpc_lvl, cfg, eval, ts,
                        sq8, c_moves, mpc_probe_depth, mpc_t_override, child_key, child_mo3_ptr, true);
                    if (std::abs(sc) >= SCORE_ABORT) {
                        if constexpr (Eval::kIncremental) {
                            if (!skip_eval_update) eval.unmake_move(P, O, sq, fl);
                        }
                        return SCORE_ABORT;
                    }
                    sc = -sc;
                    if (sc > alpha && sc < beta) {
                        sc = pvs_impl<SingleThread, true>(
                            cP, cO, depth - 1, -beta, -alpha, ply + 1, mpc_lvl, cfg, eval, ts,
                            sq8, c_moves, mpc_probe_depth, mpc_t_override, child_key, child_mo3_ptr, false);
                        if (std::abs(sc) >= SCORE_ABORT) {
                            if constexpr (Eval::kIncremental) {
                                if (!skip_eval_update) eval.unmake_move(P, O, sq, fl);
                            }
                            return SCORE_ABORT;
                        }
                        sc = -sc;
                    }
                }
                if constexpr (Eval::kIncremental) {
                    if (!skip_eval_update) eval.unmake_move(P, O, sq, fl);
                }
            }

            ++move_index;
            if (sc > best) {
                best = sc;
                best_sq = sq8;
                if (best > alpha) {
                    alpha = best;
                    if (alpha >= beta || best >= SCORE_MAX) {
                        ts.update_killer(ply, sq8);
                        ts.update_history(ply, sq8, depth, true);
                        for (uint64_t fm = failed_mask; fm; fm &= (fm - 1ULL)) {
                            ts.update_history(ply, static_cast<uint8_t>(bb::ctz(fm)), depth, false);
                        }
                        ts.update_countermove(ply, prev_sq, sq8);
                        if (cfg.cmh_scale > 0.0f && prev_sq < 64) {
                            ts.update_cmh(ply, prev_sq, sq8, depth, true);
                            for (uint64_t fm = failed_mask; fm; fm &= (fm - 1ULL)) {
                                ts.update_cmh(ply, prev_sq, static_cast<uint8_t>(bb::ctz(fm)), depth, false);
                            }
                        }
                        break;
                    }
                }
            }
            if (num_failed < 32) {
                ++num_failed;
                failed_mask |= (1ULL << sq8);
            }
        }

        if (__builtin_expect(ts.corr_hist != nullptr || ts.ts_collector != nullptr, 0)) {
            pvs_update_corr_and_ts(P, O, key, all_moves, depth, best, a0, b0, ply, empties,
                                   prev_sq, mpc_probe_depth, has_static_eval, static_eo, cfg, eval, ts);
        }

        const int16_t store_lo = (best > a0)
                                     ? static_cast<int16_t>(std::clamp(best, -SCORE_MAX, SCORE_MAX))
                                     : static_cast<int16_t>(-SCORE_INF);
        const int16_t store_hi = (best < b0)
                                     ? static_cast<int16_t>(std::clamp(best, -SCORE_MAX, SCORE_MAX))
                                     : static_cast<int16_t>(SCORE_INF);
        const uint8_t store_cost = encode_tt_cost(ts.nodes - nodes_before);
        tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                      store_lo, store_hi, best_sq, gen_, SingleThread, store_cost);
        if constexpr (IsPV) {
            if (depth >= 2) {
                pv_tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                                 store_lo, store_hi, best_sq, gen_, SingleThread, store_cost);
            }
        }
        return best;
    }

    int pvs(uint64_t P, uint64_t O, int depth, int alpha, int beta,
            int ply, bool is_pv, uint8_t mpc_lvl,
            const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
            uint8_t prev_sq = MOVE_NONE, uint64_t pre_moves = ~0ULL,
            uint8_t mpc_probe_depth = 0, float mpc_t_override = 0.0f,
            uint64_t pre_key = 0ULL,
            const eval::EndgameMoEval::MoState3* pre_mo3 = nullptr,
            bool cut_node = false) noexcept {
        if (cfg.num_threads <= 1) {
            return is_pv
                ? pvs_impl<true, true>(P, O, depth, alpha, beta, ply, mpc_lvl, cfg, eval, ts,
                                       prev_sq, pre_moves, mpc_probe_depth, mpc_t_override,
                                       pre_key, pre_mo3, cut_node)
                : pvs_impl<true, false>(P, O, depth, alpha, beta, ply, mpc_lvl, cfg, eval, ts,
                                        prev_sq, pre_moves, mpc_probe_depth, mpc_t_override,
                                        pre_key, pre_mo3, cut_node);
        }
        return is_pv
            ? pvs_impl<false, true>(P, O, depth, alpha, beta, ply, mpc_lvl, cfg, eval, ts,
                                    prev_sq, pre_moves, mpc_probe_depth, mpc_t_override,
                                    pre_key, pre_mo3, cut_node)
            : pvs_impl<false, false>(P, O, depth, alpha, beta, ply, mpc_lvl, cfg, eval, ts,
                                     prev_sq, pre_moves, mpc_probe_depth, mpc_t_override,
                                     pre_key, pre_mo3, cut_node);
    }

    TranspositionTable& tt_;
    TranspositionTable  pv_tt_{TranspositionTable::with_buckets(4096)};
    const MpcTable*     mpc_ = nullptr;
    int                 last_real_mid_d_   = 0;
    double              last_real_mid_ms_  = 0.0;
    int                 last_real_mid_ply_ = -1;
    Eval                base_eval_;
    uint8_t             gen_ = 1;
    std::unique_ptr<LocalEndgameTT>              main_local_tt_;
    std::unique_ptr<detail::CorrectionHistory>   main_corr_hist_;
    std::shared_ptr<const eval::EndgameMoEval>   mo_eval_;
    std::shared_ptr<const eval::MidMoEval>       mid_mo_eval_;

    std::atomic<bool> stop_flag_{false};
    std::atomic<bool> shared_in_ladder_{false};
    std::atomic<int>  shared_ladder_stage_{-1};
    std::mutex pool_mtx_;
    std::condition_variable pool_cv_;
    std::condition_variable done_cv_;
    std::vector<std::thread> workers_;
    std::vector<uint64_t> worker_nodes_;
    bool shutdown_ = false;
    uint64_t job_epoch_ = 0;
    uint64_t eval_epoch_ = 0;
    uint64_t aux_epoch_ = 0;
    int active_workers_ = 0;

    uint64_t job_P_ = 0;
    uint64_t job_O_ = 0;
    int job_ply_ = 0;
    int job_target_depth_ = 0;
    SearchConfig job_cfg_{};
    std::chrono::steady_clock::time_point job_deadline_{};
    bool job_has_deadline_ = false;
};

} // namespace p2c::search
