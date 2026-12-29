                tt_store_fast(key, 3u, false, mpc_lvl, lo, hi, MOVE_NONE, gen_, SingleThread, 0);
            }
            out_ret = mpc_ret;
            return true;
        }
        if (mpc_probed && (tt_m1 == MOVE_NONE || tt_m1_depth < 1u)) {
            TTData ptd{};
            if (tt_probe_fast(key, ptd, SingleThread) && ptd.best_move < 64 && ((moves >> ptd.best_move) & 1ULL)) {
                tt_m1 = ptd.best_move;
                tt_m1_depth = ptd.is_exact ? 63u : ptd.depth;
            }
        }
        return false;
    }

    // E37-C: Flat specialized depth==3 non-PV NWS midgame search (0-bit identical to pvs() depth==3)
    template <bool SingleThread>
    [[gnu::noinline]]
    int pvs_depth3_nws_impl(uint64_t P, uint64_t O, int alpha, int ply, int empties,
                            uint8_t mpc_lvl, const SearchConfig& cfg, Eval& eval,
                            detail::ThreadState& ts,
                            uint8_t prev_sq = MOVE_NONE, uint64_t pre_moves = ~0ULL,
                            uint8_t mpc_probe_depth = 0, float mpc_t_override = 0.0f,
                            uint64_t pre_key = 0ULL, bool cut_node = false,
                            bool tt_already_probed = false,
                            uint8_t pre_tt_m1 = MOVE_NONE,
                            uint8_t pre_tt_m2 = MOVE_NONE,
                            uint8_t pre_tt_m1_depth = 0) noexcept {
        const uint64_t nodes_before = ts.nodes;
        ++ts.nodes;
        if (check_abort_fast(ts.abort, ts.nodes)) return SCORE_ABORT;

        const int beta = alpha + 1;
        const uint64_t key = (pre_key != 0ULL) ? pre_key : hash_board(P, O);

        uint8_t tt_m1 = pre_tt_m1;
        uint8_t tt_m2 = pre_tt_m2;
        uint8_t tt_m1_depth = pre_tt_m1_depth;

        if (!tt_already_probed && pre_moves != 0ULL) {
            TTData td{};
            if (tt_probe_fast(key, td, SingleThread)) {
                tt_m1 = td.best_move;
                tt_m2 = td.second_move;
                if (tt_m1 < 64) {
                    tt_m1_depth = td.is_exact ? 63u : td.depth;
                }
                if (td.is_exact && td.mpc_level == 0 && td.depth >= empties) {
                    const int lo = (td.score_lo <= -SCORE_INF) ? -SCORE_INF : static_cast<int>(td.score_lo) * SCORE_UNIT;
                    const int hi = (td.score_hi >=  SCORE_INF) ?  SCORE_INF : static_cast<int>(td.score_hi) * SCORE_UNIT;
                    if (lo >= beta) return lo;
                    if (hi <= alpha) return hi;
                    if (lo == hi) return lo;
                } else if (!td.is_exact && td.depth >= 3 && td.mpc_level <= mpc_lvl) {
                    if (td.score_lo >= beta) return td.score_lo;
                    if (td.score_hi <= alpha) return td.score_hi;
                    if (td.mpc_level == mpc_lvl && td.score_lo == td.score_hi) return td.score_lo;
                }
            }
        }

        uint64_t moves = (pre_moves != ~0ULL) ? pre_moves : bb::get_moves(P, O);
        if (__builtin_expect(moves == 0ULL, 0)) {
            const uint64_t opp_moves = bb::get_moves(O, P);
            if (opp_moves == 0ULL) {
                return final_disc_diff(P, O) * SCORE_UNIT;
            }
            if constexpr (Eval::kIncremental) {
                eval.make_pass();
            }
            const int sc = pvs_depth3_nws_impl<SingleThread>(
                O, P, -beta, ply, empties, mpc_lvl, cfg, eval, ts,
                MOVE_NONE, opp_moves, mpc_probe_depth, mpc_t_override, 0ULL, !cut_node);
            if constexpr (Eval::kIncremental) {
                eval.unmake_pass();
            }
            if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
            return -sc;
        }

        uint8_t  pre_tt_m1_sq  = MOVE_NONE;
        uint64_t pre_tt_m1_fl  = 0ULL;
        uint64_t pre_tt_m1_cP  = 0ULL;
        uint64_t pre_tt_m1_cO  = 0ULL;
        uint64_t pre_tt_m1_key = 0ULL;
        if (cfg.d2_tt_probe && tt_m1 < 64 && ((moves >> tt_m1) & 1ULL)) {
            pre_tt_m1_sq  = tt_m1;
            pre_tt_m1_fl  = bb::calc_flip_unchecked(P, O, tt_m1);
            pre_tt_m1_cP  = O ^ pre_tt_m1_fl;
            pre_tt_m1_cO  = P ^ pre_tt_m1_fl ^ (1ULL << tt_m1);
            pre_tt_m1_key = hash_board(pre_tt_m1_cP, pre_tt_m1_cO);
            tt_.prefetch(pre_tt_m1_key);
        }

        // Midgame d=3 -> ds=1 MPC (0-bit identical to pvs() depth==3)
        if (cfg.mid_mpc_d3 && mpc_lvl > 0 && cfg.mpc_enabled && mpc_ != nullptr &&
            std::abs(alpha) < SCORE_MAX && std::abs(beta) < SCORE_MAX) {
            int mpc_ret = 0;
            if (d3_try_mid_mpc<SingleThread>(P, O, moves, key, alpha, beta, ply, empties,
                                             mpc_lvl, mpc_probe_depth, mpc_t_override, cut_node,
                                             cfg, eval, ts, tt_m1, tt_m1_depth, mpc_ret)) {
                return mpc_ret;
            }
        }

        const int a0 = alpha;
        const int b0 = beta;
        int best = -SCORE_INF;
        uint8_t best_sq = MOVE_NONE;
        uint64_t failed_mask = 0ULL;
        int num_failed = 0;

        auto eval_d3_child = [&](int sq, uint64_t fl, uint64_t cP, uint64_t cO,
                                 uint64_t c_moves, int cur_alpha,
                                 uint64_t known_child_key = 0ULL) -> int {
            const uint8_t sq8 = static_cast<uint8_t>(sq);
            const int child_alpha = -cur_alpha - 1;
            const int child_beta  = -cur_alpha;
            const int child_empties = empties - 1;
            bool child_tt_hit = false;
            int child_tt_sc = 0;
            uint8_t c_tt_m1 = MOVE_NONE, c_tt_m2 = MOVE_NONE;
            uint64_t child_key = known_child_key;
            const bool pre_d2_probe = (cfg.d2_tt_probe && c_moves != 0ULL);
            if (pre_d2_probe) {
                if (child_key == 0ULL) child_key = hash_board(cP, cO);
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
                if (check_abort_fast(ts.abort, ts.nodes)) return SCORE_ABORT;
                return -child_tt_sc;
            }
            if constexpr (Eval::kIncremental) {
                eval.make_move(P, O, sq, fl);
            }
            const int sc = pvs_depth2_nws_impl<SingleThread>(
                cP, cO, child_alpha, ply + 1, child_empties, mpc_lvl, cfg, eval, ts,
                sq8, c_moves, mpc_probe_depth, child_key,
                pre_d2_probe, c_tt_m1, c_tt_m2);
            if constexpr (Eval::kIncremental) {
                eval.unmake_move(P, O, sq, fl);
            }
            if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
            return -sc;
        };

        const bb::FlipContextHybrid fctx(P, O);
        struct D3Move {
            uint64_t fl;
            uint64_t c_moves;
            int      ord;
            uint8_t  sq;
        };
        D3Move list[MAX_MOVES];
        int n = 0;
        bool need_list = false;

        // Phase 0: tt_m1, Phase 1: tt_m2, Phase 2: single move or sorted list
        int phase = 0;
        int list_i = 0;
        uint64_t list0_key = 0ULL;
        for (;;) {
            int sq;
            uint64_t fl, cP, cO, c_moves;
            uint64_t child_known_key = 0ULL;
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
                    child_known_key = pre_tt_m1_key;
                } else {
                    fl = fctx.calc_flip_unchecked(sq);
                    cP = O ^ fl;
                    cO = P ^ fl ^ (1ULL << sq);
                }
                if (cP == 0ULL) {
                    tt_store_fast(key, 3u, false, mpc_lvl,
                                  static_cast<int16_t>(SCORE_MAX), static_cast<int16_t>(SCORE_INF),
                                  static_cast<uint8_t>(sq), gen_, SingleThread);
                    return SCORE_MAX;
                }
                c_moves = ~0ULL;
            } else if (phase == 2) {
                ++phase;
                if (moves == 0ULL) break;
                if ((moves & (moves - 1ULL)) == 0ULL) {
                    sq = bb::ctz(moves);
                    fl = fctx.calc_flip_unchecked(sq);
                    cP = O ^ fl;
                    if (cP == 0ULL) {
                        tt_store_fast(key, 3u, false, mpc_lvl,
                                      static_cast<int16_t>(SCORE_MAX), static_cast<int16_t>(SCORE_INF),
                                      static_cast<uint8_t>(sq), gen_, SingleThread);
                        return SCORE_MAX;
                    }
                    cO = P ^ fl ^ (1ULL << sq);
                    c_moves = ~0ULL;
                } else {
                    need_list = true;
                    const uint8_t k0 = ts.killers[ply & 63][0];
                    const uint8_t k1 = ts.killers[ply & 63][1];
                    const uint8_t cm = (prev_sq < 64) ? ts.countermoves[ply & 1][prev_sq] : MOVE_NONE;
                    const int cmh_q4 = (cfg.cmh_scale > 0.0f && prev_sq < 64)
                        ? static_cast<int>(std::lround(static_cast<double>(cfg.cmh_scale) * 16.0)) : 0;
                    uint64_t m = moves;
                    while (m) {
                        const int msq = bb::ctz(m);
                        m &= (m - 1ULL);
                        const uint64_t mfl = fctx.calc_flip_unchecked(msq);
                        const uint64_t mcP = O ^ mfl;
                        if (mcP == 0ULL) {
                            tt_store_fast(key, 3u, false, mpc_lvl,
                                          static_cast<int16_t>(SCORE_MAX), static_cast<int16_t>(SCORE_INF),
                                          static_cast<uint8_t>(msq), gen_, SingleThread);
                            return SCORE_MAX;
                        }
                        const uint64_t mcO = P ^ mfl ^ (1ULL << msq);
                        const uint64_t mc_moves = bb::get_moves(mcP, mcO);
                        const int opp_wmob = bb::popcount(mc_moves) + bb::popcount_corners(mc_moves);
                        const int kc_bonus = (msq == k0) ? 48 : ((msq == k1) ? 32 : ((msq == cm) ? 24 : 0));
                        const int cmh_val = (cmh_q4 > 0)
                            ? ((static_cast<int>(ts.cmh[ply & 1][prev_sq][msq]) * cmh_q4) >> 4) : 0;
                        int ord = ts.history[ply & 1][msq] + detail::STATIC_SQ_BONUS[msq]
                                - opp_wmob * 16 + kc_bonus + cmh_val;
                        if (ts.tid > 0) {
                            ord += ((msq * 5 + ts.tid * 11) & 15);
                        }
                        list[n++] = D3Move{mfl, mc_moves, ord, static_cast<uint8_t>(msq)};
                    }
                    int best_d3 = 0;
                    for (int j = 1; j < n; ++j) {
                        if (list[j].ord > list[best_d3].ord) best_d3 = j;
                    }
                    if (best_d3 != 0) std::swap(list[0], list[best_d3]);
                    if (cfg.d2_tt_probe && list[0].c_moves != 0ULL) {
                        const uint64_t l0_cP = O ^ list[0].fl;
                        const uint64_t l0_cO = P ^ list[0].fl ^ (1ULL << list[0].sq);
                        list0_key = hash_board(l0_cP, l0_cO);
                        tt_.prefetch(list0_key);
                    }
                    continue;
                }
            } else {
                if (!need_list || list_i >= n) break;
                if (list_i > 0) {
                    int best_idx = list_i;
                    for (int j = list_i + 1; j < n; ++j) {
                        if (list[j].ord > list[best_idx].ord) best_idx = j;
                    }
                    if (best_idx != list_i) std::swap(list[list_i], list[best_idx]);
                } else {
                    child_known_key = list0_key;
                }
                const auto& dm = list[list_i++];
                sq = dm.sq;
                fl = dm.fl;
                cP = O ^ fl;
                cO = P ^ fl ^ (1ULL << sq);
                c_moves = dm.c_moves;
            }

            const int sc = eval_d3_child(sq, fl, cP, cO, c_moves, alpha, child_known_key);
            if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
            const uint8_t sq8 = static_cast<uint8_t>(sq);
            if (sc > best) {
                best = sc;
                best_sq = sq8;
                if (best > alpha) {
                    alpha = best;
                    if (alpha >= beta || best >= SCORE_MAX) {
                        ts.update_killer(ply, sq8);
                        ts.update_history(ply, sq8, 3, true);
                        for (uint64_t fm = failed_mask; fm; fm &= (fm - 1ULL)) {
                            ts.update_history(ply, static_cast<uint8_t>(bb::ctz(fm)), 3, false);
                        }
                        ts.update_countermove(ply, prev_sq, sq8);
                        if (cfg.cmh_scale > 0.0f && prev_sq < 64) {
                            ts.update_cmh(ply, prev_sq, sq8, 3, true);
                            for (uint64_t fm = failed_mask; fm; fm &= (fm - 1ULL)) {
                                ts.update_cmh(ply, prev_sq, static_cast<uint8_t>(bb::ctz(fm)), 3, false);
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
            if (phase == 3 && !need_list) break;
        }

        const int16_t store_lo = (best > a0)
                                     ? static_cast<int16_t>(std::clamp(best, -SCORE_MAX, SCORE_MAX))
                                     : static_cast<int16_t>(-SCORE_INF);
        const int16_t store_hi = (best < b0)
                                     ? static_cast<int16_t>(std::clamp(best, -SCORE_MAX, SCORE_MAX))
                                     : static_cast<int16_t>(SCORE_INF);
        const uint8_t store_cost = encode_tt_cost(ts.nodes - nodes_before);
        tt_store_fast(key, 3u, false, mpc_lvl, store_lo, store_hi, best_sq, gen_, SingleThread, store_cost);
        return best;
    }

    int pvs_depth3_nws(uint64_t P, uint64_t O, int alpha, int ply, int empties,
                       uint8_t mpc_lvl, const SearchConfig& cfg, Eval& eval,
                       detail::ThreadState& ts,
                       uint8_t prev_sq = MOVE_NONE, uint64_t pre_moves = ~0ULL,
                       uint8_t mpc_probe_depth = 0, float mpc_t_override = 0.0f,
                       uint64_t pre_key = 0ULL, bool cut_node = false) noexcept {
        return (cfg.num_threads <= 1)
            ? pvs_depth3_nws_impl<true>(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                          prev_sq, pre_moves, mpc_probe_depth, mpc_t_override,
                                          pre_key, cut_node)
            : pvs_depth3_nws_impl<false>(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                           prev_sq, pre_moves, mpc_probe_depth, mpc_t_override,
                                           pre_key, cut_node);
    }

    [[gnu::noinline]]
    int pvs_eg_mo_legacy_eval(uint64_t P, uint64_t O, uint64_t cP, uint64_t cO,
                              int sq, uint64_t fl, int empties,
                              const eval::EndgameMoEval::D1State& eg_mo_st,
                              bool use_v2) const noexcept {
        return use_v2
            ? mo_eval_->evaluate_d1_child(eg_mo_st, sq, fl, empties - 1)
            : mo_eval_->evaluate(cP, cO, empties - 1);
        (void)P; (void)O;
    }

    [[gnu::noinline]]
    void pvs_eg_1ply_mo_refine(uint64_t P, uint64_t O, int n, int alpha, int beta,
                               int empties, const SearchConfig& cfg, detail::ThreadState& ts,
                               detail::ThreadState::OrderedMove* list,
                               const eval::EndgameMoEval::MoState3* child_mo3,
                               const int16_t* base_arr, uint8_t* idx_arr) const noexcept {
        const int top_k = std::min(n, std::max(1, cfg.eg_1ply_top_k));
        for (int i = 0; i < n; ++i) idx_arr[i] = static_cast<uint8_t>(i);
        for (int k = 0; k < top_k; ++k) {
            int best_j = k;
            for (int j = k + 1; j < n; ++j) {
                if (list[idx_arr[j]].order_score > list[idx_arr[best_j]].order_score) {
                    best_j = j;
                }
            }
            if (best_j != k) std::swap(idx_arr[k], idx_arr[best_j]);
        }
        const int32_t sort_alpha_eg = static_cast<int32_t>(std::max(-SCORE_MAX, -beta - 384));
        const int32_t sort_beta_eg  = static_cast<int32_t>(std::min(SCORE_MAX, -alpha + 384));
        int32_t best_opp_eval = SCORE_INF;
        for (int k = 0; k < top_k; ++k) {
            const int idx = idx_arr[k];
            const uint64_t fl = list[idx].fl;
            const uint64_t cP = O ^ fl;
            const uint64_t cO = P ^ fl ^ (1ULL << list[idx].sq);
            const int32_t dyn_beta_eg = (best_opp_eval < SCORE_INF - 512)
                ? std::min(sort_beta_eg, best_opp_eval + 384)
                : sort_beta_eg;
            const int32_t child_eval1 = detail::shallow_mo_1ply_ab_v3(
                cP, cO, list[idx].c_moves, empties - 1,
                mo_eval_.get(), child_mo3[idx], sort_alpha_eg, dyn_beta_eg, ts.nodes
            );
            if (child_eval1 < best_opp_eval) best_opp_eval = child_eval1;
            int ord = -static_cast<int>(child_eval1) + (base_arr[idx] >> 2);
            if (ts.tid > 0) {
                ord += ((list[idx].sq * 5 + ts.tid * 11) & 15);
            }
            list[idx].order_score = ord;
        }
    }

    template <bool IsPV>
    [[gnu::noinline]]
    void pvs_mid_1ply_mo_refine(uint64_t P, uint64_t O, int n, int ply, int child_beta_cut,
                                const SearchConfig& cfg, detail::ThreadState& ts,
                                detail::ThreadState::OrderedMove* list,
                                const eval::EndgameMoEval::MoState3* child_mo3,
                                const int16_t* base_arr, uint8_t* idx_arr) const noexcept {
        const int top_k = (cfg.mo_1ply_top_k > 0)
            ? std::min(n, cfg.mo_1ply_top_k + (IsPV ? 1 : 0))
            : n;
        for (int i = 0; i < n; ++i) idx_arr[i] = static_cast<uint8_t>(i);
        for (int k = 0; k < top_k; ++k) {
            int best_j = k;
            for (int j = k + 1; j < n; ++j) {
                if (list[idx_arr[j]].order_score > list[idx_arr[best_j]].order_score) {
                    best_j = j;
                }
            }
            if (best_j != k) std::swap(idx_arr[k], idx_arr[best_j]);
        }
        int best_parent_eval = -SCORE_INF;
        for (int k = 0; k < top_k; ++k) {
            const int idx = idx_arr[k];
            const uint64_t fl = list[idx].fl;
            const uint64_t cP = O ^ fl;
            const uint64_t cO = P ^ fl ^ (1ULL << list[idx].sq);
            const int dyn_beta_cut = (best_parent_eval > -SCORE_INF + 512)
                ? std::min(child_beta_cut, -best_parent_eval + 384)
                : child_beta_cut;
            const int child_eval = eval_1ply_mo_mid3(
                cP, cO, list[idx].c_moves, ply + 1,
                dyn_beta_cut, child_mo3[idx], *mid_mo_eval_, ts
            );
            if (-child_eval > best_parent_eval) {
                best_parent_eval = -child_eval;
            }
            int ord = (1 << 20) - child_eval + (base_arr[idx] >> 2);
            if (ts.tid > 0) {
                ord += ((list[idx].sq * 5 + ts.tid * 11) & 15);
            }
            list[idx].order_score = ord;
        }
    }

    template <bool IsPV>
    [[gnu::noinline]]
    void pvs_prepare_moves_legacy_ord(uint64_t P, uint64_t O, int n, int depth, int alpha,
                                      int ply, int empties, bool use_eval_mo, bool use_eg_mo,
                                      bool use_eg_mo_v2, bool use_1ply_mo, uint8_t prev_sq,
                                      const SearchConfig& cfg, const Eval& eval,
                                      detail::ThreadState& ts,
                                      detail::ThreadState::PlyScratch& scratch) const noexcept {
        auto* const list     = scratch.list;
        auto* const base_arr = scratch.base_arr;
        auto* const idx_arr  = scratch.idx_arr;
        const int sort_alpha = std::max(-SCORE_MAX, alpha - 384);
        const int child_beta_cut = -sort_alpha;
        const int cmh_q4 = (cfg.cmh_scale > 0.0f && prev_sq < 64)
            ? static_cast<int>(std::lround(static_cast<double>(cfg.cmh_scale) * 16.0)) : 0;

        eval::EndgameMoEval::D1State eg_mo_st{};
        if (use_eg_mo_v2) {
            eval::EndgameMoEval::prepare_d1_state(P, O, eg_mo_st);
        }
        [[maybe_unused]] detail::pre_inv_state_t<Eval> mo_st{};
        [[maybe_unused]] detail::pre_inv_state_t<Eval> mo_d2_st{};
        if constexpr (detail::has_d2_to_d1_v<Eval> && detail::has_mo_delta_v<Eval>) {
            if (use_1ply_mo) {
                eval.prepare_d1_state(mo_st);
                eval.prepare_d2_state(mo_d2_st);
            } else if (use_eval_mo && !use_eg_mo) {
                eval.prepare_d1_state(mo_st);
            }
        } else if constexpr (detail::has_reg_diff_v<Eval>) {
            if (use_eval_mo && !use_eg_mo) {
                eval.prepare_d1_state(mo_st);
            }
        }

        for (int i = 0; i < n; ++i) {
            const uint8_t sq = list[i].sq;
            const uint64_t fl = list[i].fl;
            const uint64_t cP = O ^ fl;
            const uint64_t cO = P ^ fl ^ (1ULL << sq);
            const int base = base_arr[i];
            const int cmh_val = (cmh_q4 > 0)
                ? ((static_cast<int>(ts.cmh[ply & 1][prev_sq][sq]) * cmh_q4) >> 4) : 0;
            int ord;
            if (use_eval_mo) {
                if (use_eg_mo) {
                    const int child_eval = pvs_eg_mo_legacy_eval(P, O, cP, cO, sq, fl, empties, eg_mo_st, use_eg_mo_v2);
                    ord = -child_eval + (base >> 2) + (cmh_val >> 1);
                } else if constexpr (detail::has_mo_delta_v<Eval>) {
                    const int child_eval = eval.eval_mo_delta_neon(mo_st, sq, fl, ply + 1);
                    ord = -child_eval + (base >> 2) + (cmh_val >> 1);
                } else if constexpr (detail::has_reg_diff_v<Eval>) {
                    const int child_eval = eval.eval_linear64_delta_neon(mo_st, sq, fl, ply + 1);
                    ord = -child_eval + (base >> 2) + (cmh_val >> 1);
                } else {
                    ord = base + cmh_val;
                }
            } else {
                ord = base + cmh_val;
            }
            if (ts.tid > 0) {
                ord += ((sq * 5 + ts.tid * 11) & 15);
            }
            list[i].order_score = ord;
        }

        if (use_1ply_mo) {
            const int top_k = (cfg.mo_1ply_top_k > 0)
                ? std::min(n, cfg.mo_1ply_top_k + (IsPV ? 1 : 0))
                : n;
            for (int i = 0; i < n; ++i) idx_arr[i] = static_cast<uint8_t>(i);
            for (int k = 0; k < top_k; ++k) {
                int best_j = k;
                for (int j = k + 1; j < n; ++j) {
                    if (list[idx_arr[j]].order_score > list[idx_arr[best_j]].order_score) best_j = j;
                }
                if (best_j != k) std::swap(idx_arr[k], idx_arr[best_j]);
            }
            int best_parent_eval = -SCORE_INF;
            for (int k = 0; k < top_k; ++k) {
                const int idx = idx_arr[k];
                const uint64_t fl = list[idx].fl;
                const uint64_t cP = O ^ fl;
                const uint64_t cO = P ^ fl ^ (1ULL << list[idx].sq);
                const int dyn_beta_cut = (best_parent_eval > -SCORE_INF + 512)
                    ? std::min(child_beta_cut, -best_parent_eval + 384)
                    : child_beta_cut;
                int child_eval = 0;
                if constexpr (detail::has_d2_to_d1_v<Eval> && detail::has_mo_delta_v<Eval>) {
                    detail::pre_inv_state_t<Eval> child_d1_st{};
                    eval.compute_d2_to_d1_state(mo_d2_st, list[idx].sq, fl, child_d1_st);
                    child_eval = eval_1ply_mo_nott(
                        cP, cO, list[idx].c_moves, ply + 1,
                        dyn_beta_cut, child_d1_st, eval, ts
                    );
                }
                if (-child_eval > best_parent_eval) best_parent_eval = -child_eval;
                int ord = (1 << 20) - child_eval + (base_arr[idx] >> 2);
                if (ts.tid > 0) ord += ((list[idx].sq * 5 + ts.tid * 11) & 15);
                list[idx].order_score = ord;
            }
            for (int k = top_k; k < n; ++k) {
                list[idx_arr[k]].order_score -= (1 << 20);
            }
        }
        (void)depth;
    }

    template <bool SingleThread, bool IsPV>
    [[gnu::noinline]]
    int pvs_prepare_moves(uint64_t P, uint64_t O, uint64_t moves, uint64_t key,
                          uint64_t nodes_before, int depth, int alpha, int beta,
                          int ply, int empties, uint8_t mpc_lvl, uint8_t prev_sq,
                          uint8_t mpc_probe_depth, bool do_etc, bool child_needs_mo3,
                          bool& has_inv_mo3, eval::EndgameMoEval::MoState3& inv_mo3,
                          const eval::EndgameMoEval::MoState3* pre_mo3,
                          const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                          detail::ThreadState::PlyScratch& scratch,
                          int& best, uint8_t& best_sq, int& move_index,
                          bool& out_has_child_mo3, int& out_imm_score) noexcept {
        const bool use_eval_mo = (depth >= 4);
        auto* const list      = scratch.list;
        auto* const child_mo3 = scratch.child_mo3;
        auto* const etc_bonus = scratch.etc_bonus;
        auto* const base_arr  = scratch.base_arr;
        auto* const idx_arr   = scratch.idx_arr;

        [[maybe_unused]] auto calc_two_wmob_plus_wpot = [](uint64_t c_moves, uint64_t cP, uint64_t cO) noexcept -> int {
            const uint64_t pot = bb::get_potential_mobility_bb(cP, cO);
#if defined(__ARM_NEON) || defined(__aarch64__)
            const uint64x2_t v = vcombine_u64(vcreate_u64(c_moves), vcreate_u64(pot));
            const uint16x8_t p16 = vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u64(v)));
            const uint32x4_t p32 = vpaddlq_u16(p16);
            const uint64x2_t p64 = vpaddlq_u32(p32);
            const int m_cnt = static_cast<int>(vgetq_lane_u64(p64, 0));
            const int p_cnt = static_cast<int>(vgetq_lane_u64(p64, 1));
            return (m_cnt + bb::popcount_corners(c_moves)) * 2 + (p_cnt + bb::popcount_corners(pot));
#else
            return (bb::popcount(c_moves) + bb::popcount_corners(c_moves)) * 2
                 + (bb::popcount(pot) + bb::popcount_corners(pot));
#endif
        };

        const bool mid_mo_ready = (mid_mo_eval_ != nullptr && mid_mo_eval_->is_valid());
        const bool eg_mo_v3_ready = (mo_eval_ != nullptr && mo_eval_->loaded && mo_eval_->is_v3());
        const bool use_eg_fast = (depth >= empties && eg_mo_v3_ready &&
                                  !(mpc_probe_depth == 0 && (IsPV ? (empties >= 20) : (empties >= cfg.eg_1ply_min_empties && alpha > -SCORE_MAX + 512))));
        const bool use_mid_fast = (depth < empties && depth < (IsPV ? 9 : 10) && (!use_eval_mo || mid_mo_ready));
        if (!do_etc && (use_eg_fast || use_mid_fast)) {
            const uint8_t k0 = ts.killers[ply & 63][0];
            const uint8_t k1 = ts.killers[ply & 63][1];
            const uint8_t cm = (prev_sq < 64) ? ts.countermoves[ply & 1][prev_sq] : MOVE_NONE;
            const bool use_mo3 = use_eval_mo;
            out_has_child_mo3 = use_mo3;
            const bool need_store_child_mo3 = use_mo3 && child_needs_mo3;
            if (use_mo3 && !has_inv_mo3) {
                const auto cur_mo3 = (pre_mo3 != nullptr)
                    ? *pre_mo3
                    : eval::EndgameMoEval::init_state_v3(P, O);
                inv_mo3 = eval::EndgameMoEval::invert_v3(cur_mo3);
                has_inv_mo3 = true;
            }
            const int8_t* mo_w = use_mo3
                ? (use_eg_fast ? mo_eval_->stage_weights_v3(empties - 1) : mid_mo_eval_->stage_weights(ply + 1))
                : nullptr;
            const int32_t mo_b = use_mo3
                ? (use_eg_fast ? mo_eval_->stage_bias_v3(empties - 1) : mid_mo_eval_->stage_bias(ply + 1))
                : 0;
            const int cmh_q4 = (cfg.cmh_scale > 0.0f && prev_sq < 64)
                ? ((cfg.cmh_scale == 1.0f) ? 16 : static_cast<int>(std::lround(static_cast<double>(cfg.cmh_scale) * 16.0)))
                : 0;
            const int* const hist_ply = ts.history[ply & 1].data();
            const int16_t* const cmh_row  = (cmh_q4 > 0) ? ts.cmh[ply & 1][prev_sq].data() : nullptr;

            int n = 0;
            int best_0 = 0;
            int best_ord = std::numeric_limits<int>::min();
            const bb::FlipContextHybrid fctx(P, O);
            uint64_t m = moves;
            while (m) {
                const int sq = bb::ctz(m);
                m &= (m - 1);
                const uint64_t fl = fctx.calc_flip_unchecked(sq);
                const uint64_t cP = O ^ fl;
                if (cP == 0ULL) {
                    tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                                  static_cast<int16_t>(SCORE_MAX), static_cast<int16_t>(SCORE_INF),
                                  static_cast<uint8_t>(sq), gen_, SingleThread);
                    out_imm_score = SCORE_MAX;
                    return -1;
                }
                const uint64_t cO = P ^ fl ^ (1ULL << sq);
                const uint64_t c_moves = bb::get_moves(cP, cO);
                const int kc_bonus = (sq == k0) ? 48 : ((sq == k1) ? 32 : ((sq == cm) ? 24 : 0));
#if P2C_MID_SKIP_POT_MOB
                const int opp_wmob = bb::popcount(c_moves) + bb::popcount_corners(c_moves);
                const int mob_pen = use_mo3 ? (opp_wmob * 24) : (opp_wmob * 16);
#else
                const int mob_pen = (depth >= 5)
                    ? (calc_two_wmob_plus_wpot(c_moves, cP, cO) * 12)
                    : ((bb::popcount(c_moves) + bb::popcount_corners(c_moves)) * 16);
#endif
                const int base = hist_ply[sq] + detail::STATIC_SQ_BONUS[sq] - mob_pen + kc_bonus;
                const int cmh_val = (cmh_row != nullptr)
                    ? ((static_cast<int>(cmh_row[sq]) * cmh_q4) >> 4) : 0;
                int ord;
                if (use_mo3) {
                    const auto c_st = eval::EndgameMoEval::step_from_inv_v3(inv_mo3, sq, fl);
                    if (need_store_child_mo3) child_mo3[n] = c_st;
                    const int child_eval = eval::EndgameMoEval::evaluate_state_v3_with_ptr(c_st, mo_w, mo_b);
                    ord = -child_eval + (base >> 2) + (cmh_val >> 1);
                } else {
                    ord = base + cmh_val;
                }
                if (ts.tid > 0) {
                    ord += ((sq * 5 + ts.tid * 11) & 15);
                }
                list[n].fl = fl;
                list[n].c_moves = c_moves;
                list[n].key = 0ULL;
                list[n].order_score = ord;
                list[n].sq = static_cast<uint8_t>(sq);
                scratch.ord[n] = static_cast<uint8_t>(n);
                scratch.sort_key[n] = (static_cast<uint64_t>(static_cast<uint32_t>(ord) ^ 0x80000000u) << 32) | static_cast<uint64_t>(n);
                if (ord > best_ord) {
                    best_ord = ord;
                    best_0 = n;
                }
                ++n;
            }
            if (n <= 0) {
                out_has_child_mo3 = false;
                return 0;
            }
            if (best_0 != 0) {
                std::swap(scratch.ord[0], scratch.ord[best_0]);
                std::swap(scratch.sort_key[0], scratch.sort_key[best_0]);
            }
            if (depth >= 2 && (empties > 16 || depth < empties)) {
                const uint64_t bfl = list[best_0].fl;
                const uint64_t bcP = O ^ bfl;
                const uint64_t bcO = P ^ bfl ^ (1ULL << list[best_0].sq);
                const uint64_t bck = hash_board(bcP, bcO);
                list[best_0].key = bck;
                tt_.prefetch(bck);
            }
            return n;
        }

        int n = 0;
        const bb::FlipContextHybrid fctx(P, O);
        uint64_t m = moves;
        while (m) {
            const int sq = bb::ctz(m);
            m &= (m - 1);
            const uint64_t fl = fctx.calc_flip_unchecked(sq);
            const uint64_t cP = O ^ fl;
            if (cP == 0ULL) {
                tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                              static_cast<int16_t>(SCORE_MAX), static_cast<int16_t>(SCORE_INF),
                              static_cast<uint8_t>(sq), gen_, SingleThread);
                out_imm_score = SCORE_MAX;
                return -1;
            }
            const uint64_t cO = P ^ fl ^ (1ULL << sq);
            uint64_t ck = 0ULL;
            if (do_etc) {
                ck = hash_board(cP, cO);
                tt_.prefetch(ck);
                etc_bonus[n] = 0;
            }
            list[n].fl  = fl;
            list[n].key = ck;
            list[n].sq  = static_cast<uint8_t>(sq);
            ++n;
        }

        if (do_etc) {
            const int c_depth   = depth - 1;
            const int c_empties = empties - 1;
            for (int i = 0; i < n; ++i) {
                TTData ctd{};
                if (!tt_probe_fast(list[i].key, ctd, SingleThread)) continue;

                const bool exact_ok = (ctd.is_exact && ctd.mpc_level == 0 && ctd.depth >= c_empties);
                const bool mid_ok   = (!ctd.is_exact && ctd.depth >= c_depth && ctd.mpc_level <= mpc_lvl);
                const bool valid_ok = exact_ok || mid_ok;

                if (valid_ok && ctd.score_hi < SCORE_INF) {
                    const int child_hi_neg = ctd.is_exact
                        ? (-static_cast<int>(ctd.score_hi) * SCORE_UNIT)
                        : -static_cast<int>(ctd.score_hi);
                    if (child_hi_neg >= beta) {
                        const int16_t cb = static_cast<int16_t>(std::clamp(child_hi_neg, -SCORE_MAX, SCORE_MAX));
                        const uint8_t etc_cost = encode_tt_cost(ts.nodes - nodes_before);
                        tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                                      cb, static_cast<int16_t>(SCORE_INF), list[i].sq, gen_, SingleThread, etc_cost);
                        out_imm_score = child_hi_neg;
                        return -1;
                    }
                }

                if (valid_ok && ctd.score_lo > -SCORE_INF) {
                    const int parent_hi = ctd.is_exact
                        ? (-static_cast<int>(ctd.score_lo) * SCORE_UNIT)
                        : -static_cast<int>(ctd.score_lo);
                    if (parent_hi <= alpha) {
                        if (parent_hi > best) {
                            best    = parent_hi;
                            best_sq = list[i].sq;
                        }
                        ++move_index;
                        list[i]      = list[--n];
                        etc_bonus[i] = etc_bonus[n];
                        --i;
                        continue;
                    }
                }

                const bool c_rel = ctd.is_exact || (ctd.depth >= c_depth - 2 && ctd.mpc_level <= mpc_lvl);
                if (ctd.score_hi < SCORE_INF) {
                    const int parent_lo = ctd.is_exact
                        ? (-static_cast<int>(ctd.score_hi) * SCORE_UNIT)
                        : -static_cast<int>(ctd.score_hi);
                    if (parent_lo >= beta && c_rel) {
                        etc_bonus[i] = static_cast<int16_t>(std::clamp(2048 + (parent_lo >> 3), -30000, 30000));
                    } else if (parent_lo >= alpha) {
                        etc_bonus[i] = static_cast<int16_t>(std::clamp(
                            (ctd.depth >= 3 || ctd.is_exact)
                                ? (256 + (parent_lo >> 3))
                                : (128 + (parent_lo >> 4)),
                            -30000, 30000));
                    }
                }
                if (etc_bonus[i] == 0 && ctd.score_lo > -SCORE_INF) {
                    const int parent_hi = ctd.is_exact
                        ? (-static_cast<int>(ctd.score_lo) * SCORE_UNIT)
                        : -static_cast<int>(ctd.score_lo);
                    if (parent_hi <= alpha) {
                        etc_bonus[i] = static_cast<int16_t>(std::clamp(
                            (ctd.depth >= 3 || ctd.is_exact)
                                ? (-512 + std::min(0, parent_hi >> 3))
                                : -256,
                            -30000, 30000));
                    }
                }
            }
        }

        if (n <= 0) {
            out_has_child_mo3 = false;
            return 0;
        }
        if (n == 1) {
            list[0].c_moves = ~0ULL;
            list[0].order_score = 0;
            scratch.ord[0] = 0;
            scratch.sort_key[0] = 0x80000000ULL << 32;
            out_has_child_mo3 = false;
            return 1;
        }

        const uint8_t k0 = ts.killers[ply & 63][0];
        const uint8_t k1 = ts.killers[ply & 63][1];
        const uint8_t cm = (prev_sq < 64) ? ts.countermoves[ply & 1][prev_sq] : MOVE_NONE;
        const bool use_eg_mo = (use_eval_mo && depth >= empties && mo_eval_ != nullptr && mo_eval_->loaded);
        const bool use_eg_mo_v3 = (use_eg_mo && mo_eval_->is_v3());
        const bool use_eg_mo_v2 = (use_eg_mo && !use_eg_mo_v3 && mo_eval_->is_v2());
        const bool use_eg_1ply_mo = use_eg_mo_v3 && (mpc_probe_depth == 0) &&
            (IsPV ? (empties >= 20 && n >= 4)
                  : (empties >= cfg.eg_1ply_min_empties && n >= 5 && alpha > -SCORE_MAX + 512));
        const bool use_mid_mo = (use_eval_mo && !use_eg_mo && depth < empties &&
                                 mid_mo_eval_ != nullptr && mid_mo_eval_->is_valid());
        const bool use_1ply_mo = (use_mid_mo || (detail::has_d2_to_d1_v<Eval> && detail::has_mo_delta_v<Eval>)) &&
                                 !use_eg_mo && (depth < empties) && (n >= 3) &&
                                 (depth >= (IsPV ? 9 : 10));
        const bool has_child_mo3 = (use_eg_mo_v3 || use_mid_mo);
        out_has_child_mo3 = has_child_mo3;
        const bool need_store_child_mo3 = has_child_mo3 && (child_needs_mo3 || use_1ply_mo || use_eg_1ply_mo);
        if (has_child_mo3 && !has_inv_mo3) {
            const auto cur_mo3 = (pre_mo3 != nullptr)
                ? *pre_mo3
                : eval::EndgameMoEval::init_state_v3(P, O);
            inv_mo3 = eval::EndgameMoEval::invert_v3(cur_mo3);
            has_inv_mo3 = true;
        }
        const int sort_alpha = std::max(-SCORE_MAX, alpha - 384);
        const int child_beta_cut = -sort_alpha;
        const int8_t* eg_v3_w = use_eg_mo_v3 ? mo_eval_->stage_weights_v3(empties - 1) : nullptr;
        const int32_t eg_v3_b = use_eg_mo_v3 ? mo_eval_->stage_bias_v3(empties - 1) : 0;
        const int8_t* mid_v3_w = use_mid_mo ? mid_mo_eval_->stage_weights(ply + 1) : nullptr;
        const int32_t mid_v3_b = use_mid_mo ? mid_mo_eval_->stage_bias(ply + 1) : 0;
        const int cmh_q4 = (cfg.cmh_scale > 0.0f && prev_sq < 64)
            ? ((cfg.cmh_scale == 1.0f) ? 16 : static_cast<int>(std::lround(static_cast<double>(cfg.cmh_scale) * 16.0)))
            : 0;
        const bool fast_mo_path = !use_eval_mo || use_eg_mo_v3 || use_mid_mo;

        const int8_t* mo3_w = use_eg_mo_v3 ? eg_v3_w : mid_v3_w;
        const int32_t mo3_b = use_eg_mo_v3 ? eg_v3_b : mid_v3_b;
        for (int i = 0; i < n; ++i) {
            const uint8_t sq = list[i].sq;
            const uint64_t fl = list[i].fl;
            const uint64_t cP = O ^ fl;
            const uint64_t cO = P ^ fl ^ (1ULL << sq);
            const uint64_t c_moves = bb::get_moves(cP, cO);
            list[i].c_moves = c_moves;
            const int kc_bonus = (sq == k0) ? 48 : ((sq == k1) ? 32 : ((sq == cm) ? 24 : 0));
            int mob_pen;
#if P2C_MID_SKIP_POT_MOB
            const int opp_wmob = bb::popcount(c_moves) + bb::popcount_corners(c_moves);
            if (use_eval_mo) {
                mob_pen = use_1ply_mo ? (opp_wmob * 12) : (opp_wmob * 24);
            } else if (depth >= 5) {
                const int opp_wpot = bb::get_weighted_potential_mobility(cP, cO);
                mob_pen = opp_wmob * 24 + opp_wpot * 12;
            } else {
                mob_pen = opp_wmob * 16;
            }
#else
            if (use_1ply_mo) {
                mob_pen = calc_two_wmob_plus_wpot(c_moves, cP, cO) * 6;
            } else if (depth >= 5) {
                mob_pen = calc_two_wmob_plus_wpot(c_moves, cP, cO) * 12;
            } else {
                mob_pen = (bb::popcount(c_moves) + bb::popcount_corners(c_moves)) * 16;
            }
#endif
            const int etc_b = do_etc ? static_cast<int>(etc_bonus[i]) : 0;
            const int base = ts.history[ply & 1][sq] + detail::STATIC_SQ_BONUS[sq]
                           - mob_pen + etc_b + kc_bonus;
            base_arr[i] = static_cast<int16_t>(std::clamp(base, -30000, 30000));
            if (__builtin_expect(!fast_mo_path, 0)) continue;
            const int cmh_val = (cmh_q4 > 0)
                ? ((static_cast<int>(ts.cmh[ply & 1][prev_sq][sq]) * cmh_q4) >> 4) : 0;
            int ord;
            if (use_eval_mo) {
                const auto c_st = eval::EndgameMoEval::step_from_inv_v3(inv_mo3, sq, fl);
                if (need_store_child_mo3) child_mo3[i] = c_st;
                const int child_eval = eval::EndgameMoEval::evaluate_state_v3_with_ptr(c_st, mo3_w, mo3_b);
                ord = -child_eval + (base >> 2) + (cmh_val >> 1);
            } else {
                ord = base + cmh_val;
            }
            if (ts.tid > 0) {
                ord += ((sq * 5 + ts.tid * 11) & 15);
            }
            list[i].order_score = ord;
        }

        if (__builtin_expect(!fast_mo_path, 0)) {
            pvs_prepare_moves_legacy_ord<IsPV>(
                P, O, n, depth, alpha, ply, empties, use_eval_mo, use_eg_mo,
                use_eg_mo_v2, use_1ply_mo, prev_sq, cfg, eval, ts, scratch
            );
        } else if (use_1ply_mo) {
            pvs_mid_1ply_mo_refine<IsPV>(P, O, n, ply, child_beta_cut, cfg, ts,
                                         list, child_mo3, base_arr, idx_arr);
        }

        if (__builtin_expect(use_eg_1ply_mo, 0)) {
            pvs_eg_1ply_mo_refine(P, O, n, alpha, beta, empties, cfg, ts, list, child_mo3, base_arr, idx_arr);
        }

        int best_0 = 0;
        for (int i = 0; i < n; ++i) {
            scratch.ord[i] = static_cast<uint8_t>(i);
            scratch.sort_key[i] = (static_cast<uint64_t>(static_cast<uint32_t>(list[i].order_score) ^ 0x80000000u) << 32) | static_cast<uint64_t>(i);
            if (list[i].order_score > list[best_0].order_score) best_0 = i;
        }
        if (best_0 != 0) {
            std::swap(scratch.ord[0], scratch.ord[best_0]);
            std::swap(scratch.sort_key[0], scratch.sort_key[best_0]);
        }
        if (!do_etc && depth >= 2 && (empties > 16 || depth < empties) && list[best_0].key == 0ULL) {
            const uint64_t bfl = list[best_0].fl;
            const uint64_t bcP = O ^ bfl;
            const uint64_t bcO = P ^ bfl ^ (1ULL << list[best_0].sq);
            const uint64_t bck = hash_board(bcP, bcO);
            list[best_0].key = bck;
            tt_.prefetch(bck);
        }
        return n;
    }

    template <bool SingleThread>
    [[gnu::noinline]]
    int pvs_exact_handoff(uint64_t P, uint64_t O, int alpha, int beta, int empties,
                          uint64_t pre_moves, bool eg_mpc_active,
                          detail::ThreadState& ts) noexcept {
        if (alpha >= SCORE_MAX) return SCORE_MAX;
        if (beta <= -SCORE_MAX) return -SCORE_MAX;
        int a_eg = std::clamp(floor_div128(alpha), -64, 64);
        int b_eg = std::clamp(ceil_div128(beta), -64, 64);
        if (a_eg >= b_eg) b_eg = a_eg + 1;
        const uint8_t parity = compute_parity(P, O);
        struct LocalTTCompactGuard {
            LocalEndgameTT* ltt;
            bool prev;
            LocalTTCompactGuard(LocalEndgameTT* p, bool compact) noexcept
                : ltt(p), prev(p ? p->is_compact() : false) {
                if (ltt) ltt->set_compact_mode(compact);
            }
            ~LocalTTCompactGuard() noexcept {
                if (ltt) ltt->set_compact_mode(prev);
            }
        } compact_guard(ts.local_tt, eg_mpc_active);
        const int eg = detail::solve_endgame_tt_abort<SingleThread>(
            P, O, a_eg, b_eg, parity, empties, tt_, gen_, ts.nodes, ts.abort, ts.tid,
            ts.local_tt, mo_eval_.get(), pre_moves);
        if (std::abs(eg) >= SCORE_ABORT) return SCORE_ABORT;
        return eg * SCORE_UNIT;
    }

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
