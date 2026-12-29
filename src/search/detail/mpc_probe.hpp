// Responsibility: SearchEngine leaf evaluation, pvs_try_mpc (UA-MPC/cut-asym), Multi-Cut, and TT/ETC helpers.
// Included inside class SearchEngine<Eval>; complete member functions only.

    [[gnu::noinline]]
    int pvs_leaf_eval(uint64_t P, uint64_t O, uint64_t moves, int alpha, int beta,
                      int ply, int empties, bool is_pv, uint8_t mpc_lvl,
                      uint8_t prev_sq, uint8_t mpc_probe_depth,
                      const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts) const noexcept {
        if constexpr (detail::has_cascade_fg_v<Eval>) {
            if (__builtin_expect(ts.fg_collector != nullptr, 0) &&
                !is_pv && beta == alpha + 1 && empties > 20 && std::abs(alpha) < SCORE_MAX) {
                int16_t ys1 = 0, yg2 = 0, yfull = 0;
                uint16_t sig = 0;
                eval.evaluate_components(P, O, ply, moves, ys1, yg2, yfull, sig);
                ts.fg_collector->template record_leaf<Eval>(
                    static_cast<uint8_t>(Eval::stage_for_ply(ply)),
                    static_cast<uint8_t>(mpc_probe_depth > 0 ? 1 : 0),
                    static_cast<uint8_t>(empties),
                    alpha, ys1, yg2, yfull, sig
                );
                if (!cfg.fast_gate || mpc_lvl == 0) {
                    return apply_corr(yfull, P, O, ply, empties, prev_sq, cfg, ts);
                }
            }
            if (!is_pv && beta == alpha + 1 && cfg.fast_gate && (mpc_lvl > 0) &&
                std::abs(alpha) < SCORE_MAX && std::abs(beta) < SCORE_MAX) {
                const int fg_mode = (mpc_probe_depth > 0) ? 1 : 0;
                bool lazy_hit = false;
                const eval::EvalOutput eo = eval.evaluate_cascade_lazy(
                    P, O, ply, moves, alpha, beta, fg_mode, lazy_hit, nullptr, empties
                );
                return apply_corr(eo.score, P, O, ply, empties, prev_sq, cfg, ts);
            }
        } else if constexpr (Eval::kHasFastGate) {
            if (!is_pv && cfg.fast_gate &&
                std::abs(alpha) < SCORE_MAX && std::abs(beta) < SCORE_MAX) {
                const float fg_sig = (mpc_ != nullptr) ? mpc_->fast_gate_sigma(ply / 10) : 640.0f;
                const int fg_margin = static_cast<int>(std::ceil(cfg.fast_gate_mult * fg_sig));
                bool lazy_hit = false;
                eval::EvalOutput eo;
                if constexpr (detail::has_reg_diff_v<Eval>) {
                    eo = eval.evaluate_lazy_with_moves(P, O, ply, moves, alpha, beta, fg_margin, lazy_hit);
                } else {
                    eo = eval.evaluate_lazy(P, O, ply, alpha, beta, fg_margin, lazy_hit);
                }
                return apply_corr(eo.score, P, O, ply, empties, prev_sq, cfg, ts);
            }
        }
        eval::EvalOutput eo = eval.evaluate_with_moves(P, O, ply, moves);
        return apply_corr(eo.score, P, O, ply, empties, prev_sq, cfg, ts);
    }

    template <bool SingleThread>
    [[gnu::noinline]]
    bool pvs_try_mpc(uint64_t P, uint64_t O, uint64_t moves, uint64_t key,
                     int depth, int alpha, int beta, int ply, int empties,
                     uint8_t mpc_lvl, uint8_t prev_sq, uint8_t mpc_probe_depth,
                     float mpc_t_override, const eval::EndgameMoEval::MoState3* pre_mo3,
                     bool cut_node, const SearchConfig& cfg, Eval& eval,
                     detail::ThreadState& ts, eval::EvalOutput& static_eo,
                     bool& has_static_eval, uint8_t& tt_m1, uint8_t& tt_m1_depth,
                     int& out_ret) noexcept {
        MpcEntry me{};
        int ds = 0;
        int margin = 0;
        bool mpc_ready = false;
        bool is_eg_mpc = false;
        float cur_eg_t = cfg.endgame_mpc_t;
        float cur_mid_t = cfg.mpc_t_base;
        const float eg_sigma_mult = std::clamp(1.0f + cfg.eg_k_scale, 0.50f, 2.00f);
        uint16_t leaf_sig_used = 0;

        auto init_mpc_t = [&](bool is_eg) noexcept {
            is_eg_mpc = is_eg;
            const uint8_t base_mid_lvl = resolve_midgame_mpc_level(cfg);
            cur_eg_t = cfg.multi_stage_mpc ? MpcTable::selectivity_t(mpc_lvl) : cfg.endgame_mpc_t;
            cur_mid_t = (mpc_lvl < base_mid_lvl)
                ? std::max(cfg.mpc_t_base, MpcTable::selectivity_t(mpc_lvl))
                : cfg.mpc_t_base;
            if (mpc_t_override > 0.0f) {
                cur_eg_t  = std::max(cur_eg_t, mpc_t_override);
                cur_mid_t = std::max(cur_mid_t, mpc_t_override);
            }
            if (!is_eg && depth == 3) {
                cur_mid_t += cfg.mid_mpc_d3_t_offset;
            }
        };

        if (depth >= empties && cfg.endgame_mpc_empties > 0 &&
            empties >= MpcTable::kEgMpcMinEmpties && empties <= MpcTable::kEgMpcMaxEmpties) {
            if (mpc_->get_eg_entry(empties, me)) {
                init_mpc_t(true);
                ds = eg_mpc_shallow_depth(empties);
                mpc_ready = (ds >= 1);
            }
        } else if (depth < empties && depth >= (cfg.mid_mpc_d3 ? 3 : 4) && depth <= MpcTable::kMaxDepth) {
            if (mpc_->get_entry(ply, depth, me)) {
                init_mpc_t(false);
                ds = eg_d2_shallow_depth(depth);
                mpc_ready = (ds >= 1);
            }
        } else if (cfg.static_mpc && mpc_probe_depth == 0 && depth < empties && depth == 2) {
            if (mpc_->get_entry(ply, 2, me)) {
                if (!has_static_eval) {
                    static_eo = eval.evaluate_with_moves(P, O, ply, moves);
                    static_eo.score = static_cast<int16_t>(
                        apply_corr(static_eo.score, P, O, ply, empties, prev_sq, cfg, ts));
                    has_static_eval = true;
                }
                const uint16_t leaf_sig = Eval::kHasSigma ? static_eo.sigma : 0;
                const int s_margin = mpc_->calc_margin(me, cfg.mpc_t_base, ply, empties, leaf_sig, cfg.mpc_dyn_t, cfg.mpc_dyn_t_slope);
                const int pred = MpcTable::predict_score(me, static_eo.score);
                if (beta + s_margin <= SCORE_MAX && pred >= beta + s_margin) {
                    out_ret = beta;
                    return true;
                }
                if (alpha - s_margin >= -SCORE_MAX && pred <= alpha - s_margin) {
                    out_ret = alpha;
                    return true;
                }
            }
        }

        if (!mpc_ready) return false;

        const float s_0_to_ds = mpc_->mid_sigma_units(ply, ds, 0);
        const float gate_k = is_eg_mpc ? cfg.eg_mpc_gate_k : cfg.mid_mpc_gate_k;
        const int gate_pad = static_cast<int>(std::ceil(gate_k * s_0_to_ds));
        bool pass_stage1 = true;
        const bool ua_active = cfg.use_ua_mpc && (cfg.ua_mpc_strength > 0.0f) && mpc_->has_ua(is_eg_mpc);
        float ua_scale_used = 1.0f;
        const bool asym_mid_mpc = cfg.cut_asym_mpc && !is_eg_mpc &&
                                  (mpc_probe_depth == 0) && (cfg.cut_mpc_t_delta > 0.0f);
        const float t_mid_beta  = asym_mid_mpc
            ? (cut_node ? std::max(0.35f, cur_mid_t - cfg.cut_mpc_t_delta) : cur_mid_t)
            : cur_mid_t;
        const float t_mid_alpha = asym_mid_mpc
            ? (cur_mid_t + cfg.cut_mpc_t_delta)
            : cur_mid_t;
        int margin_beta = margin;
        int margin_alpha = margin;
        auto compute_margins = [&](uint16_t sig) noexcept {
            if (is_eg_mpc) {
                margin = mpc_->calc_eg_margin(me, cur_eg_t, ply, sig, eg_sigma_mult);
                margin_beta = margin;
                margin_alpha = margin;
            } else if (!asym_mid_mpc) {
                margin = mpc_->calc_margin(me, cur_mid_t, ply, empties, sig, cfg.mpc_dyn_t, cfg.mpc_dyn_t_slope);
                margin_beta = margin;
                margin_alpha = margin;
            } else {
                margin_beta  = mpc_->calc_margin(me, t_mid_beta,  ply, empties, sig, cfg.mpc_dyn_t, cfg.mpc_dyn_t_slope);
                margin_alpha = mpc_->calc_margin(me, t_mid_alpha, ply, empties, sig, cfg.mpc_dyn_t, cfg.mpc_dyn_t_slope);
                margin = std::min(margin_beta, margin_alpha);
            }
        };
        auto check_stage1_ua = [&](int eval_sc1, int base_margin) noexcept -> bool {
            const int min_m = static_cast<int>(std::floor(static_cast<float>(base_margin) * mpc_->ua_min_scale(is_eg_mpc)));
            bool may_static_cut = false;
            if (cfg.static_mpc && !is_eg_mpc && mpc_probe_depth == 0 && depth >= 8 && depth < empties) {
                const float t0 = std::max(cur_mid_t, cfg.mpc_t_base) + cfg.static_mpc_d8_t_offset;
                const int min_margin0 = static_cast<int>(std::ceil(t0 * std::hypot(me.sigma, s_0_to_ds)));
                const int pred0 = MpcTable::predict_score(me, eval_sc1);
                may_static_cut = (beta + min_margin0 <= SCORE_MAX && pred0 >= beta + min_margin0) ||
                                 (alpha - min_margin0 >= -SCORE_MAX && pred0 <= alpha - min_margin0);
            }
            const bool may_probe = (eval_sc1 >= beta)
                ? ((beta + min_m <= SCORE_MAX) && (eval_sc1 >= beta + min_m - gate_pad))
                : ((alpha - min_m >= -SCORE_MAX) && (eval_sc1 <= alpha - min_m + gate_pad));
            return may_static_cut || may_probe;
        };

        if constexpr (Eval::kHasSigma && detail::has_eval_score_only_v<Eval> && detail::has_eval_sigma_only_v<Eval>) {
            const int16_t sc_only = static_cast<int16_t>(
                apply_corr(eval.evaluate_score_only(ply), P, O, ply, empties, prev_sq, cfg, ts));
            static_eo = eval::EvalOutput{sc_only, 0u};
            has_static_eval = true;
            if (!eval.use_sigma()) {
                leaf_sig_used = 0u;
                compute_margins(0u);
                if (ua_active && !check_stage1_ua(static_cast<int>(sc_only), margin)) {
                    pass_stage1 = false;
                }
            } else {
                const int eval_sc1 = static_cast<int>(sc_only);
                const float t_mid_min = asym_mid_mpc ? std::min(t_mid_beta, t_mid_alpha) : cur_mid_t;
                int min_margin = is_eg_mpc
                    ? mpc_->calc_eg_margin(me, cur_eg_t, ply, 1u, eg_sigma_mult)
                    : mpc_->calc_margin(me, t_mid_min, ply, empties, 1u, cfg.mpc_dyn_t, cfg.mpc_dyn_t_slope);
                if (ua_active) {
                    min_margin = static_cast<int>(std::floor(static_cast<float>(min_margin) * mpc_->ua_min_scale(is_eg_mpc)));
                }
                bool may_static_cut = false;
                if (cfg.static_mpc && !is_eg_mpc && mpc_probe_depth == 0 && depth >= 8 && depth < empties) {
                    const float t0 = std::max(cur_mid_t, cfg.mpc_t_base) + cfg.static_mpc_d8_t_offset;
                    const int min_margin0 = static_cast<int>(std::ceil(t0 * std::hypot(me.sigma, s_0_to_ds)));
                    const int pred0 = MpcTable::predict_score(me, eval_sc1);
                    may_static_cut = (beta + min_margin0 <= SCORE_MAX && pred0 >= beta + min_margin0) ||
                                     (alpha - min_margin0 >= -SCORE_MAX && pred0 <= alpha - min_margin0);
                }
                const bool may_probe = (eval_sc1 >= beta)
                    ? ((beta + min_margin <= SCORE_MAX) && (eval_sc1 >= beta + min_margin - gate_pad))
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

