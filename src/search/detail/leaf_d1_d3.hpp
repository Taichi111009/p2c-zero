            uint64_t cP = O ^ fl;
            uint64_t cO = P ^ fl ^ (1ULL << sq);
            int ord;
            if (sq == tt_m1) {
                ord = 1 << 30;
            } else if (sq == tt_m2) {
                ord = 1 << 29;
            } else {
                const uint64_t c_moves = bb::get_moves(cP, cO);
                const int opp_wmob = bb::popcount(c_moves) + bb::popcount_corners(c_moves);
                const int opp_wpot = bb::get_weighted_potential_mobility(cP, cO);
                const int kc_bonus = (sq == ts.killers[ply & 63][0]) ? 48
                                   : ((sq == ts.killers[ply & 63][1]) ? 32 : 0);
                const int base = ts.history[ply & 1][sq] + detail::STATIC_SQ_BONUS[sq]
                               - opp_wmob * 24 - opp_wpot * 12 + kc_bonus;
                if (depth >= 4) {
                    int child_eval;
                    if constexpr (detail::has_mo_delta_v<Eval>) {
                        child_eval = eval.eval_mo_delta_neon(root_mo_st, sq, fl, ply + 1);
                    } else if constexpr (detail::has_reg_diff_v<Eval>) {
                        child_eval = eval.eval_linear64_delta_neon(root_mo_st, sq, fl, ply + 1);
                    } else {
                        child_eval = eval.evaluate_stateless_fast(cP, cO, ply + 1).score;
                    }
                    ord = -child_eval + (base >> 2);
                } else {
                    ord = base;
                }
                if (ts.tid > 0) {
                    ord += ((sq * 5 + ts.tid * 11) & 15);
                }
            }
            list[n++] = OrderedMove{cP, cO, fl, ord, static_cast<uint8_t>(sq)};
        }

        if (n == 0) return eval.evaluate(P, O, ply).score;

        const int a0 = alpha_in;
        const int b0 = beta_in;
        int alpha = alpha_in;
        const int beta = beta_in;
        int best = -SCORE_INF;
        int second_best = -SCORE_INF;
        uint8_t best_sq = MOVE_NONE;
        bool beta_cut = false;
        uint64_t move0_nodes = 0ULL;

        const bool root_eg_mo3_avail  = (mo_eval_ != nullptr && mo_eval_->loaded && mo_eval_->is_v3());
        const bool root_mid_mo3_avail = (mid_mo_eval_ != nullptr && mid_mo_eval_->is_valid());
        const bool root_has_mo3 = (depth >= 5) && ((depth >= empties) ? root_eg_mo3_avail : root_mid_mo3_avail);
        eval::EndgameMoEval::MoState3 root_inv_mo3{};
        if (root_has_mo3) {
            root_inv_mo3 = eval::EndgameMoEval::invert_v3(eval::EndgameMoEval::init_state_v3(P, O));
        }

        for (int i = 0; i < n; ++i) {
            int best_idx = i;
            for (int j = i + 1; j < n; ++j) {
                if (list[j].order_score > list[best_idx].order_score) {
                    best_idx = j;
                }
            }
            if (best_idx != i) std::swap(list[i], list[best_idx]);

            const auto& mv = list[i];
            eval::EndgameMoEval::MoState3 root_child_mo3{};
            const eval::EndgameMoEval::MoState3* root_child_mo3_ptr = nullptr;
            if (root_has_mo3) {
                root_child_mo3 = eval::EndgameMoEval::step_from_inv_v3(root_inv_mo3, mv.sq, mv.fl);
                root_child_mo3_ptr = &root_child_mo3;
            }
            if constexpr (Eval::kIncremental) {
                eval.make_move(P, O, mv.sq, mv.fl);
            }
            int sc;
            if (i == 0) {
                const bool root_is_pv = (beta > alpha + 1);
                const uint64_t n0_before = ts.nodes;
                sc = pvs(mv.cP, mv.cO, depth - 1, -beta, -alpha, ply + 1, root_is_pv, mpc_lvl, cfg, eval, ts,
                         mv.sq, ~0ULL, 0, 0.0f, 0ULL, root_child_mo3_ptr, !root_is_pv);
                move0_nodes = ts.nodes - n0_before;
                if (std::abs(sc) < SCORE_ABORT) sc = -sc;
            } else {
                sc = pvs(mv.cP, mv.cO, depth - 1, -alpha - 1, -alpha, ply + 1, false, mpc_lvl, cfg, eval, ts,
                         mv.sq, ~0ULL, 0, 0.0f, 0ULL, root_child_mo3_ptr, true);
                if (std::abs(sc) < SCORE_ABORT) {
                    sc = -sc;
                    if (sc > alpha && sc < beta) {
                        sc = pvs(mv.cP, mv.cO, depth - 1, -beta, -alpha, ply + 1, true, mpc_lvl, cfg, eval, ts,
                                 mv.sq, ~0ULL, 0, 0.0f, 0ULL, root_child_mo3_ptr, false);
                        if (std::abs(sc) < SCORE_ABORT) sc = -sc;
                    }
                }
            }
            if constexpr (Eval::kIncremental) {
                eval.unmake_move(P, O, mv.sq, mv.fl);
            }
            if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;

            if (sc > best) {
                if (best > second_best) second_best = best;
                best = sc;
                best_sq = mv.sq;
                if (best > alpha) {
                    alpha = best;
                    if (alpha >= beta || best >= SCORE_MAX) {
                        beta_cut = true;
                        break;
                    }
                }
            } else if (sc > second_best) {
                second_best = sc;
            }
        }

        if (out_pv_node_share != nullptr) {
            const uint64_t total_iter_nodes = ts.nodes - nodes_before;
            *out_pv_node_share = (total_iter_nodes > 0ULL)
                ? (static_cast<double>(move0_nodes) / static_cast<double>(total_iter_nodes))
                : 1.0;
        }
        if (out_easy_move != nullptr) {
            *out_easy_move = (!beta_cut && best > a0 && best < b0 &&
                              (n == 1 || (second_best <= best - 384)));
        }

        if (best_sq != MOVE_NONE && (best > a0 || out_best_move == MOVE_NONE)) {
            out_best_move = static_cast<int>(best_sq);
        }
        if (ts.corr_hist != nullptr && depth >= 4 && std::abs(best) < SCORE_MAX - 128) {
            const int corr_static = apply_corr(
                eval_static_score_only(eval, P, O, ply, moves),
                P, O, ply, empties, MOVE_NONE, cfg, ts
            );
            const bool bound_ok = (best > a0 && best < b0) ||
                                  (best >= b0 && best > corr_static) ||
                                  (best <= a0 && best < corr_static);
            if (bound_ok) {
                ts.corr_hist->update(P, O, ply, empties, MOVE_NONE, depth, best - corr_static);
            }
        }
        const int16_t clamped  = static_cast<int16_t>(std::clamp(best, -SCORE_MAX, SCORE_MAX));
        const int16_t store_lo = (best > a0) ? clamped : static_cast<int16_t>(-SCORE_INF);
        const int16_t store_hi = (best < b0) ? clamped : static_cast<int16_t>( SCORE_INF);
        const uint8_t root_cost = encode_tt_cost(ts.nodes - nodes_before);
        tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                      store_lo, store_hi, best_sq, gen_, st, root_cost);
        if (depth >= 2) {
            pv_tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                             store_lo, store_hi, best_sq, gen_, st, root_cost);
        }
        return best;
    }

    int eval_static_score_only(const Eval& eval, uint64_t P, uint64_t O,
                               int ply, uint64_t moves) const noexcept {
        if constexpr (detail::has_eval_score_only_v<Eval>) {
            (void)P; (void)O; (void)moves;
            return static_cast<int>(eval.evaluate_score_only(ply));
        } else {
            return static_cast<int>(eval.evaluate_with_moves(P, O, ply, moves).score);
        }
    }

    int apply_corr(int raw_sc, uint64_t P, uint64_t O, int ply, int empties,
                   uint8_t prev_sq, const SearchConfig& /*cfg*/,
                   const detail::ThreadState& ts) const noexcept {
        if (ts.corr_hist == nullptr) {
            return std::clamp(raw_sc, -SCORE_MAX, SCORE_MAX);
        }
        const int corr = ts.corr_hist->probe_q8(P, O, ply, empties, prev_sq, ts.corr_scale_q8);
        return std::clamp(raw_sc + corr, -SCORE_MAX, SCORE_MAX);
    }

    // E13-B: Zero make/unmake 1-ply shallow lookahead MO (NO_SELECTIVITY, no TT writes, fair node count)
    int eval_1ply_mo_nott(uint64_t cP, uint64_t cO, uint64_t c_moves, int child_ply,
                          int child_beta_cut,
                          const detail::pre_inv_state_t<Eval>& child_d1_st,
                          const Eval& eval, detail::ThreadState& ts) const noexcept {
        ++ts.nodes;
        if (c_moves == 0ULL) {
            if (bb::get_moves(cO, cP) == 0ULL) {
                return final_disc_diff(cP, cO) * SCORE_UNIT;
            }
            return -static_cast<int>(eval.evaluate_stateless_fast(cO, cP, child_ply).score);
        }
        constexpr uint64_t kCorners = 0x8100000000000081ULL;
        const uint64_t empty_c = (~(cP | cO)) & kCorners;
        const uint64_t bad_x = ((empty_c & 0x0000000000000001ULL) << 9)
                             | ((empty_c & 0x0000000000000080ULL) << 7)
                             | ((empty_c & 0x0100000000000000ULL) >> 7)
                             | ((empty_c & 0x8000000000000000ULL) >> 9);
        const uint64_t tiers[3] = {
            c_moves & kCorners,
            c_moves & ~(kCorners | bad_x),
            c_moves & bad_x
        };
        int best = -SCORE_INF;
        const bb::FlipContextHybrid fctx(cP, cO);
        for (int t = 0; t < 3; ++t) {
            uint64_t rem = tiers[t];
            while (rem) {
                const int r = bb::ctz(rem);
                rem &= (rem - 1);
                const uint64_t fl2 = fctx.calc_flip_unchecked(r);
                if ((cO ^ fl2) == 0ULL) {
                    return SCORE_MAX;
                }
                ++ts.nodes;
                int gc_sc = 0;
                if constexpr (detail::has_mo_delta_v<Eval>) {
                    gc_sc = -static_cast<int>(eval.eval_mo_delta_neon(child_d1_st, r, fl2, child_ply + 1));
                }
                if (gc_sc > best) {
                    best = gc_sc;
                    if (best >= child_beta_cut) {
                        return best;
                    }
                }
            }
        }
        return best;
    }

    // E18-B: 2-Q NEON 1-ply shallow lookahead MO using 6-stage MidMoEval (NO_SELECTIVITY, no TT writes)
    [[gnu::noinline]]
    int eval_1ply_mo_mid3(uint64_t cP, uint64_t cO, uint64_t c_moves, int child_ply,
                          int child_beta_cut,
                          const eval::EndgameMoEval::MoState3& child_st,
                          const eval::MidMoEval& mid_mo, detail::ThreadState& ts) const noexcept {
        ++ts.nodes;
        if (c_moves == 0ULL) {
            if (bb::get_moves(cO, cP) == 0ULL) {
                return final_disc_diff(cP, cO) * SCORE_UNIT;
            }
            const auto pass_st = eval::EndgameMoEval::invert_v3(child_st);
            return -static_cast<int>(mid_mo.evaluate_state(pass_st, child_ply));
        }
        const auto inv_c = eval::EndgameMoEval::invert_v3(child_st);
        constexpr uint64_t kCorners = 0x8100000000000081ULL;
        const uint64_t empty_c = (~(cP | cO)) & kCorners;
        const uint64_t bad_x = ((empty_c & 0x0000000000000001ULL) << 9)
                             | ((empty_c & 0x0000000000000080ULL) << 7)
                             | ((empty_c & 0x0100000000000000ULL) >> 7)
                             | ((empty_c & 0x8000000000000000ULL) >> 9);
        const uint64_t tiers[3] = {
            c_moves & kCorners,
            c_moves & ~(kCorners | bad_x),
            c_moves & bad_x
        };
        int best = -SCORE_INF;
        const bb::FlipContextHybrid fctx(cP, cO);
        const int8_t* mid_w = mid_mo.stage_weights(child_ply + 1);
        const int32_t mid_b = mid_mo.stage_bias(child_ply + 1);
        for (int t = 0; t < 3; ++t) {
            uint64_t rem = tiers[t];
            while (rem) {
                const int r = bb::ctz(rem);
                rem &= (rem - 1);
                const uint64_t fl2 = fctx.calc_flip_unchecked(r);
                if ((cO ^ fl2) == 0ULL) {
                    return SCORE_MAX;
                }
                ++ts.nodes;
                const auto gc_st = eval::EndgameMoEval::step_from_inv_v3(inv_c, r, fl2);
                const int gc_sc = -static_cast<int>(mid_mo.evaluate_state_with_ptr(gc_st, mid_w, mid_b));
                if (gc_sc > best) {
                    best = gc_sc;
                    if (best >= child_beta_cut) {
                        return best;
                    }
                }
            }
        }
        return best;
    }

    [[gnu::noinline]]
    int eval_d1_leaf_pass(uint64_t P, uint64_t O, int sq, uint64_t fl,
                          uint64_t cP, uint64_t cO, int ply, int empties,
                          bool stateless_only, const SearchConfig& cfg,
                          Eval& eval, const detail::ThreadState& ts) noexcept {
        const uint64_t back_moves = bb::get_moves(cO, cP);
        if (back_moves == 0ULL) {
            return final_disc_diff(cP, cO) * SCORE_UNIT;
        }
        eval::EvalOutput eo;
        if (stateless_only) {
            eo = eval.evaluate_stateless(cO, cP, ply + 1);
        } else {
            if constexpr (Eval::kIncremental) {
                eval.make_move(P, O, sq, fl);
                eval.make_pass();
            }
            eo = eval.evaluate_with_moves(cO, cP, ply + 1, back_moves);
            if constexpr (Eval::kIncremental) {
                eval.unmake_pass();
                eval.unmake_move(P, O, sq, fl);
            }
        }
        return -apply_corr(eo.score, cO, cP, ply + 1, empties - 1, MOVE_NONE, cfg, ts);
    }

    template <typename E = Eval>
    [[gnu::noinline]]
    int eval_d1_fg_record(const detail::pre_inv_state_t<E>& d1_st, int sq, uint64_t fl,
                          uint64_t cP, uint64_t cO, int ply, int alpha, int fg_mode,
                          bool use_fg, uint64_t c_moves, int empties,
                          const SearchConfig& cfg, E& eval, detail::ThreadState& ts) noexcept {
        if constexpr (detail::has_cascade_fg_v<E>) {
            int16_t ys1 = 0, yg2 = 0, yfull = 0;
            uint16_t sig = 0;
            eval.evaluate_d1_child_components(d1_st, sq, fl, cP, cO, ply + 1, c_moves,
                                              ys1, yg2, yfull, sig);
            ts.fg_collector->template record_leaf<E>(
                static_cast<uint8_t>(E::stage_for_ply(ply + 1)),
                static_cast<uint8_t>(fg_mode),
                static_cast<uint8_t>(empties - 1),
                -alpha - 1, ys1, yg2, yfull, sig
            );
            const int raw_sc = use_fg
                ? static_cast<int>(eval.evaluate_d1_child(d1_st, sq, fl, cP, cO, ply + 1,
                                                          -alpha - 1, -alpha, fg_mode, true, c_moves,
                                                          nullptr, nullptr, empties - 1).score)
                : static_cast<int>(yfull);
            return apply_corr(raw_sc, cP, cO, ply + 1, empties - 1, static_cast<uint8_t>(sq), cfg, ts);
        } else {
            (void)d1_st; (void)sq; (void)fl; (void)cP; (void)cO; (void)ply; (void)alpha;
            (void)fg_mode; (void)use_fg; (void)c_moves; (void)empties; (void)cfg; (void)eval; (void)ts;
            return 0;
        }
    }

    __attribute__((always_inline))
    inline void sync_fg_margins(const SearchConfig& cfg, detail::ThreadState& ts) const noexcept {
        if (__builtin_expect(ts.fg_mpc_cached != static_cast<const void*>(mpc_) || ts.fg_mult_cached != cfg.fast_gate_mult, 0)) {
            ts.fg_mpc_cached = static_cast<const void*>(mpc_);
            ts.fg_mult_cached = cfg.fast_gate_mult;
            for (int st = 0; st < 6; ++st) {
                const float sig = (mpc_ != nullptr) ? mpc_->fast_gate_sigma(st) : 640.0f;
                ts.fg_margins[static_cast<size_t>(st)] = static_cast<int>(std::ceil(cfg.fast_gate_mult * sig));
            }
        }
    }

    template <typename E = Eval>
    [[gnu::noinline]]
    int pvs_depth1_nws_core(uint64_t P, uint64_t O, int alpha, int ply, int empties,
                            uint8_t mpc_lvl, const SearchConfig& cfg, E& eval,
                            detail::ThreadState& ts, uint8_t prev_sq, uint64_t moves,
                            uint8_t mpc_probe_depth,
                            const detail::pre_inv_state_t<E>& d1_st,
                            bool has_pre_d1) noexcept {
        [[maybe_unused]] const bool st = (cfg.num_threads <= 1);
        [[maybe_unused]] const int beta = alpha + 1;
        [[maybe_unused]] uint64_t key = 0ULL;
        TTData td{};
        uint8_t tt_m1 = MOVE_NONE;
        uint8_t tt_m2 = MOVE_NONE;
        if constexpr (detail::needs_leaf_moves_v<E>) {
            key = hash_board(P, O);
            if (tt_probe_fast(key, td, st)) {
                tt_m1 = td.best_move;
                tt_m2 = td.second_move;
                if (td.is_exact && td.mpc_level == 0 && td.depth >= empties) {
                    const int lo = (td.score_lo <= -SCORE_INF) ? -SCORE_INF : static_cast<int>(td.score_lo) * SCORE_UNIT;
                    const int hi = (td.score_hi >=  SCORE_INF) ?  SCORE_INF : static_cast<int>(td.score_hi) * SCORE_UNIT;
                    if (lo >= beta)  return lo;
                    if (hi <= alpha) return hi;
                    if (lo == hi)    return lo;
                } else if (!td.is_exact && td.depth >= 1 && td.mpc_level <= mpc_lvl) {
                    if (td.score_lo >= beta)  return td.score_lo;
                    if (td.score_hi <= alpha) return td.score_hi;
                    if (td.mpc_level == mpc_lvl && td.score_lo == td.score_hi) return td.score_lo;
                }
            }
        }

        const bool use_fg = detail::has_cascade_fg_v<E>
            ? (cfg.fast_gate && (mpc_lvl > 0) && std::abs(alpha) < SCORE_MAX)
            : (E::kHasFastGate && cfg.fast_gate && std::abs(alpha) < SCORE_MAX);
        [[maybe_unused]] const int fg_mode = (mpc_probe_depth > 0) ? 1 : 0;
        const int fg_margin = (!detail::has_cascade_fg_v<E> && use_fg)
            ? ts.fg_margins[static_cast<size_t>(std::min((ply + 1) / 10, 5))]
            : 0;

        int best = -SCORE_INF;
        uint8_t best_sq = MOVE_NONE;
#if defined(__ARM_NEON) || defined(__aarch64__)
        if constexpr (!detail::needs_leaf_moves_v<E> && detail::has_reg_diff_v<E> &&
                      !detail::has_cascade_fg_v<E> && detail::has_d1_batch_v3_pure_v<E>) {
            if (moves != 0ULL && empties - 1 >= cfg.d1_skip_moves_empties &&
                ts.corr_hist == nullptr && eval.has_v3_pure_ds32()) {
                uint64_t tiers[4];
                int n_tiers = 0;
                if ((moves & (moves - 1ULL)) == 0ULL) {
                    tiers[0] = moves;
                    n_tiers = 1;
                } else {
                    constexpr uint64_t kCorners = 0x8100000000000081ULL;
                    const uint64_t empty_c = (~(P | O)) & kCorners;
                    const uint64_t bad_x = ((empty_c & 0x0000000000000001ULL) << 9)
                                         | ((empty_c & 0x0000000000000080ULL) << 7)
                                         | ((empty_c & 0x0100000000000000ULL) >> 7)
                                         | ((empty_c & 0x8000000000000000ULL) >> 9);
                    const uint64_t m_corners = moves & kCorners;
                    uint64_t kc_bits = 0ULL;
                    const uint8_t k0 = ts.killers[ply & 63][0];
                    const uint8_t cm = (prev_sq < 64) ? ts.countermoves[ply & 1][prev_sq] : MOVE_NONE;
                    if (k0 < 64) kc_bits |= (1ULL << k0);
                    if (cm < 64) kc_bits |= (1ULL << cm);
                    const uint64_t m_kc   = (moves & ~kCorners) & kc_bits;
                    const uint64_t m_norm = moves & ~(kCorners | m_kc | bad_x);
                    const uint64_t m_badx = (moves & bad_x) & ~m_kc;
                    if (m_corners) tiers[n_tiers++] = m_corners;
                    if (m_kc)      tiers[n_tiers++] = m_kc;
                    if (m_norm)    tiers[n_tiers++] = m_norm;
                    if (m_badx)    tiers[n_tiers++] = m_badx;
                }
                const int rc = use_fg
                    ? eval.template eval_d1_nws_batch_v3_pure<true>(
                          P, O, d1_st, ply + 1, alpha, fg_margin, tiers, n_tiers, ts.nodes, best, best_sq)
                    : eval.template eval_d1_nws_batch_v3_pure<false>(
                          P, O, d1_st, ply + 1, alpha, fg_margin, tiers, n_tiers, ts.nodes, best, best_sq);
                if (rc == 1) {
                    ts.update_killer(ply, best_sq);
                    ts.update_countermove(ply, prev_sq, best_sq);
                }
                return best;
            }
        }
#endif
        const bb::FlipContextHybrid fctx(P, O);

        auto eval_one_move = [&](int sq) -> bool {
            const uint64_t fl = fctx.calc_flip_unchecked(sq);
            const uint64_t cP = O ^ fl;
            if (cP == 0ULL) {
                best = SCORE_MAX;
                best_sq = static_cast<uint8_t>(sq);
                return true;
            }
            const uint64_t cO = P ^ fl ^ (1ULL << sq);

            ++ts.nodes;
            const uint8_t sq8 = static_cast<uint8_t>(sq);
            int child_sc;
            if constexpr (!detail::needs_leaf_moves_v<E> && detail::has_reg_diff_v<E> && !detail::has_cascade_fg_v<E>) {
                if (empties - 1 >= cfg.d1_skip_moves_empties) {
                    const eval::EvalOutput eo = eval.evaluate_d1_child(
                        d1_st, sq, fl, cP, cO, ply + 1,
                        -alpha - 1, -alpha, fg_margin, use_fg, ~0ULL
                    );
                    child_sc = apply_corr(eo.score, cP, cO, ply + 1, empties - 1, sq8, cfg, ts);
                } else {
                    const uint64_t c_moves = bb::get_moves(cP, cO);
                    if (__builtin_expect(c_moves == 0ULL, 0)) {
                        child_sc = eval_d1_leaf_pass(P, O, sq, fl, cP, cO, ply, empties,
                                                     has_pre_d1, cfg, eval, ts);
                    } else {
                        const eval::EvalOutput eo = eval.evaluate_d1_child(
                            d1_st, sq, fl, cP, cO, ply + 1,
                            -alpha - 1, -alpha, fg_margin, use_fg, c_moves
                        );
                        child_sc = apply_corr(eo.score, cP, cO, ply + 1, empties - 1, sq8, cfg, ts);
                    }
                }
            } else {
                const uint64_t c_moves = bb::get_moves(cP, cO);
                if (__builtin_expect(c_moves == 0ULL, 0)) {
                    child_sc = eval_d1_leaf_pass(P, O, sq, fl, cP, cO, ply, empties,
                                                 has_pre_d1, cfg, eval, ts);
                } else {
                    if constexpr (detail::has_cascade_fg_v<E>) {
                        if (__builtin_expect(ts.fg_collector != nullptr, 0) &&
                            empties - 1 > 20 && std::abs(-alpha - 1) < SCORE_MAX) {
                            child_sc = eval_d1_fg_record(d1_st, sq, fl, cP, cO, ply, alpha,
                                                         fg_mode, use_fg, c_moves, empties, cfg, eval, ts);
                        } else {
                            const eval::EvalOutput eo = eval.evaluate_d1_child(
                                d1_st, sq, fl, cP, cO, ply + 1,
                                -alpha - 1, -alpha, fg_mode, use_fg, c_moves,
                                nullptr, nullptr, empties - 1
                            );
                            child_sc = apply_corr(eo.score, cP, cO, ply + 1, empties - 1, sq8, cfg, ts);
                        }
                    } else if constexpr (detail::has_reg_diff_v<E>) {
                        const eval::EvalOutput eo = eval.evaluate_d1_child(
                            d1_st, sq, fl, cP, cO, ply + 1,
                            -alpha - 1, -alpha, fg_margin, use_fg, c_moves
                        );
                        child_sc = apply_corr(eo.score, cP, cO, ply + 1, empties - 1, sq8, cfg, ts);
                    } else {
                        if constexpr (E::kIncremental) eval.make_move(P, O, sq, fl);
                        eval::EvalOutput eo;
                        if (use_fg) {
                            bool dummy_hit = false;
                            eo = eval.evaluate_lazy(cP, cO, ply + 1, -alpha - 1, -alpha, fg_margin, dummy_hit);
                        } else {
                            eo = eval.evaluate_with_moves(cP, cO, ply + 1, c_moves);
                        }
                        if constexpr (E::kIncremental) eval.unmake_move(P, O, sq, fl);
                        child_sc = apply_corr(eo.score, cP, cO, ply + 1, empties - 1, sq8, cfg, ts);
                    }
                }
            }

            const int sc = -child_sc;
            if (sc > best) {
                best = sc;
                best_sq = sq8;
                if (best > alpha) {
                    ts.update_killer(ply, best_sq);
                    ts.update_countermove(ply, prev_sq, best_sq);
                    return true;
                }
            }
            return false;
        };

        uint64_t rem = moves;
        bool cut = false;
        if constexpr (detail::needs_leaf_moves_v<E>) {
            if (tt_m1 < 64 && ((rem >> tt_m1) & 1ULL)) {
                rem &= ~(1ULL << tt_m1);
                cut = eval_one_move(static_cast<int>(tt_m1));
            }
            if (!cut && tt_m2 < 64 && ((rem >> tt_m2) & 1ULL)) {
                rem &= ~(1ULL << tt_m2);
                cut = eval_one_move(static_cast<int>(tt_m2));
            }
        }

        if (!cut && rem != 0ULL) {
            uint64_t cur_m = rem;
            int tier = 4;
            uint64_t m_kc = 0ULL, m_norm = 0ULL, m_badx = 0ULL;
            if ((rem & (rem - 1ULL)) != 0ULL) {
                constexpr uint64_t kCorners = 0x8100000000000081ULL;
                const uint64_t empty_c = (~(P | O)) & kCorners;
                const uint64_t bad_x = ((empty_c & 0x0000000000000001ULL) << 9)
                                     | ((empty_c & 0x0000000000000080ULL) << 7)
                                     | ((empty_c & 0x0100000000000000ULL) >> 7)
                                     | ((empty_c & 0x8000000000000000ULL) >> 9);

                const uint64_t m_corners = rem & kCorners;
                uint64_t kc_bits = 0ULL;
                const uint8_t k0 = ts.killers[ply & 63][0];
                const uint8_t cm = (prev_sq < 64) ? ts.countermoves[ply & 1][prev_sq] : MOVE_NONE;
                if (k0 < 64) kc_bits |= (1ULL << k0);
                if (cm < 64) kc_bits |= (1ULL << cm);
                m_kc   = (rem & ~kCorners) & kc_bits;
                m_norm = rem & ~(kCorners | m_kc | bad_x);
                m_badx = (rem & bad_x) & ~m_kc;
                cur_m  = m_corners;
                tier   = 0;
            }
            for (;;) {
                if (cur_m == 0ULL) {
                    if (++tier >= 4) break;
                    cur_m = (tier == 1) ? m_kc : ((tier == 2) ? m_norm : m_badx);
                    continue;
                }
                const int sq = bb::ctz(cur_m);
                cur_m &= (cur_m - 1);
                if (eval_one_move(sq)) {
                    cut = true;
                    break;
                }
            }
        }

        if constexpr (detail::needs_leaf_moves_v<E>) {
            const int16_t clamped  = static_cast<int16_t>(std::clamp(best, -SCORE_MAX, SCORE_MAX));
            const int16_t store_lo = (best > alpha) ? clamped : static_cast<int16_t>(-SCORE_INF);
            const int16_t store_hi = (best < beta)  ? clamped : static_cast<int16_t>( SCORE_INF);
            tt_store_fast(key, 1, false, mpc_lvl, store_lo, store_hi, best_sq, gen_, st);
        }
        return best;
    }

    template <typename E = Eval>
    [[gnu::noinline]]
    int pvs_depth1_nws_prep(uint64_t P, uint64_t O, int alpha, int ply, int empties,
                            uint8_t mpc_lvl, const SearchConfig& cfg, E& eval,
                            detail::ThreadState& ts,
                            uint8_t prev_sq, uint64_t pre_moves, uint8_t mpc_probe_depth) noexcept {
        const uint64_t moves = (pre_moves != ~0ULL) ? pre_moves : bb::get_moves(P, O);
        if (moves == 0ULL) {
            const uint64_t opp_moves = bb::get_moves(O, P);
            if (opp_moves == 0ULL) {
                return final_disc_diff(P, O) * SCORE_UNIT;
            }
            if constexpr (E::kIncremental) eval.make_pass();
            const int sc = pvs_depth1_nws_prep(O, P, -alpha - 1, ply, empties, mpc_lvl, cfg, eval, ts,
                                               MOVE_NONE, opp_moves, mpc_probe_depth);
            if constexpr (E::kIncremental) eval.unmake_pass();
            if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
            return -sc;
        }
        sync_fg_margins(cfg, ts);
        detail::pre_inv_state_t<E> d1_st_local{};
        if constexpr (detail::has_reg_diff_v<E>) {
            eval.prepare_d1_state(d1_st_local);
        }
        return pvs_depth1_nws_core(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                   prev_sq, moves, mpc_probe_depth, d1_st_local, false);
    }

    // E5-A: Dedicated zero-sort, pre-inverted 0-unmake depth==1 NWS hot path
    __attribute__((always_inline))
    inline int pvs_depth1_nws(uint64_t P, uint64_t O, int alpha, int ply, int empties,
                              uint8_t mpc_lvl, const SearchConfig& cfg, Eval& eval,
                              detail::ThreadState& ts,
                              uint8_t prev_sq = MOVE_NONE, uint64_t pre_moves = ~0ULL,
                              uint8_t mpc_probe_depth = 0,
                              const detail::pre_inv_state_t<Eval>* pre_d1_st = nullptr) noexcept {
        ++ts.nodes;
        if (check_abort_fast(ts.abort, ts.nodes)) return SCORE_ABORT;
        if constexpr (detail::has_reg_diff_v<Eval>) {
            if (__builtin_expect(pre_d1_st != nullptr && pre_moves != ~0ULL && pre_moves != 0ULL, 1)) {
                return pvs_depth1_nws_core(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                           prev_sq, pre_moves, mpc_probe_depth, *pre_d1_st, true);
            }
        }
        return pvs_depth1_nws_prep(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                   prev_sq, pre_moves, mpc_probe_depth);
    }

    [[gnu::noinline]]
    bool d2_static_mpc_cut(uint64_t P, uint64_t O, uint64_t moves, int alpha, int beta,
                           int ply, int empties, uint8_t prev_sq,
                           const SearchConfig& cfg, const Eval& eval,
                           const detail::ThreadState& ts,
                           const detail::pre_inv_state_t<Eval>& d2_st,
                           int& out_ret) const noexcept {
        MpcEntry me{};
        if (!mpc_->get_entry(ply, 2, me)) return false;
        const float t_d2 = std::max(cfg.mpc_t_base + cfg.static_mpc_d2_t_offset, 1.30f);
        int static_sc;
        int s_margin;
        if constexpr (!detail::needs_leaf_moves_v<Eval> && detail::has_d2_to_d1_v<Eval> &&
                      detail::has_eval_score_from_d2_state_v<Eval>) {
            s_margin = mpc_->calc_margin(me, t_d2, ply, empties, 0u, cfg.mpc_dyn_t, cfg.mpc_dyn_t_slope);
            if constexpr (Eval::kHasFastGate && detail::has_eval_score_from_d2_state_lazy_v<Eval>) {
                if (cfg.fast_gate && ts.corr_hist == nullptr &&
                    std::abs(me.a - 1.0f) < 1e-4f && std::abs(me.b) < 1e-4f) {
                    const float fg_sig = mpc_->fast_gate_sigma(ply / 10);
                    const int fg_margin = static_cast<int>(std::ceil(cfg.fast_gate_mult * fg_sig));
                    static_sc = static_cast<int>(eval.eval_score_from_d2_state_lazy(
                        ply, d2_st, alpha - s_margin, beta + s_margin, fg_margin));
                } else {
                    static_sc = static_cast<int>(eval.eval_score_from_d2_state(ply, d2_st));
                }
            } else {
                static_sc = static_cast<int>(eval.eval_score_from_d2_state(ply, d2_st));
            }
            static_sc = apply_corr(static_sc, P, O, ply, empties, prev_sq, cfg, ts);
        } else {
            (void)d2_st;
            const eval::EvalOutput seo = eval.evaluate_with_moves(P, O, ply, moves);
            static_sc = apply_corr(static_cast<int>(seo.score), P, O, ply, empties, prev_sq, cfg, ts);
            const uint16_t leaf_sig = Eval::kHasSigma ? seo.sigma : 0u;
            s_margin = mpc_->calc_margin(me, t_d2, ply, empties, leaf_sig, cfg.mpc_dyn_t, cfg.mpc_dyn_t_slope);
        }
        const int pred = MpcTable::predict_score(me, static_sc);
        if (beta + s_margin <= SCORE_MAX && pred >= beta + s_margin) {
            out_ret = beta;
            return true;
        }
        if (alpha - s_margin >= -SCORE_MAX && pred <= alpha - s_margin) {
            out_ret = alpha;
            return true;
        }
        return false;
    }

    template <bool SingleThread>
    [[gnu::noinline]]
    bool d2_search_rest(uint64_t P, uint64_t O, uint64_t rem, int alpha, int ply, int empties,
                        uint8_t mpc_lvl, uint8_t prev_sq, uint8_t mpc_probe_depth,
                        const bb::FlipContextHybrid& fctx,
                        const detail::pre_inv_state_t<Eval>& d2_st,
                        const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                        int& best, uint8_t& best_sq, bool& aborted) noexcept {
        constexpr uint64_t kCorners = 0x8100000000000081ULL;
        const uint64_t empty_c = (~(P | O)) & kCorners;
        const uint64_t bad_x = ((empty_c & 0x0000000000000001ULL) << 9)
                             | ((empty_c & 0x0000000000000080ULL) << 7)
                             | ((empty_c & 0x0100000000000000ULL) >> 7)
                             | ((empty_c & 0x8000000000000000ULL) >> 9);
        struct D2Move {
            uint64_t fl;
            uint64_t c_moves;
            int      ord;
            uint8_t  sq;
        };
        D2Move d2_list[MAX_MOVES];
        int d2_n = 0;
        const uint8_t k1 = ts.killers[ply & 63][1];
        uint64_t m = rem;
        while (m) {
            const int sq = bb::ctz(m);
            m &= (m - 1ULL);
            const uint64_t fl = fctx.calc_flip_unchecked(sq);
            const uint64_t cP = O ^ fl;
            if (cP == 0ULL) {
                best = SCORE_MAX;
                best_sq = static_cast<uint8_t>(sq);
                return true;
            }
            const uint64_t cO = P ^ fl ^ (1ULL << sq);
            if constexpr (detail::needs_leaf_moves_v<Eval>) {
                tt_.prefetch(hash_board(cP, cO));
            }
            const uint64_t c_moves = bb::get_moves(cP, cO);
            const int opp_wmob = bb::popcount(c_moves) + bb::popcount_corners(c_moves);
            int ord = ts.history[ply & 1][sq] + detail::STATIC_SQ_BONUS[sq] - opp_wmob * 16;
            if (sq == k1) ord += 32;
            if (((bad_x >> sq) & 1ULL) != 0ULL) ord -= 48;
            d2_list[d2_n++] = D2Move{fl, c_moves, ord, static_cast<uint8_t>(sq)};
        }
        uint8_t d2_ord[MAX_MOVES];
        for (int i = 0; i < d2_n; ++i) d2_ord[i] = static_cast<uint8_t>(i);
        for (int i = 0; i < d2_n; ++i) {
            int bi = i;
            for (int j = i + 1; j < d2_n; ++j) {
                if (d2_list[d2_ord[j]].ord > d2_list[d2_ord[bi]].ord) bi = j;
            }
            if (bi != i) std::swap(d2_ord[i], d2_ord[bi]);
            const auto& dm = d2_list[d2_ord[i]];
            const uint64_t cP = O ^ dm.fl;
            const uint64_t cO = P ^ dm.fl ^ (1ULL << dm.sq);
            int child_sc;
            if constexpr (!detail::needs_leaf_moves_v<Eval> && detail::has_d2_to_d1_v<Eval>) {
                if (__builtin_expect(dm.c_moves != 0ULL, 1)) {
                    detail::pre_inv_state_t<Eval> child_d1_st;
                    eval.compute_d2_to_d1_state(d2_st, dm.sq, dm.fl, child_d1_st);
                    child_sc = pvs_depth1_nws(
                        cP, cO, -alpha - 1, ply + 1, empties - 1, mpc_lvl, cfg, eval, ts,
                        dm.sq, dm.c_moves, mpc_probe_depth, &child_d1_st
                    );
                } else {
                    if constexpr (Eval::kIncremental) eval.make_move(P, O, dm.sq, dm.fl);
                    child_sc = pvs_depth1_nws(
                        cP, cO, -alpha - 1, ply + 1, empties - 1, mpc_lvl, cfg, eval, ts,
                        dm.sq, dm.c_moves, mpc_probe_depth
                    );
                    if constexpr (Eval::kIncremental) eval.unmake_move(P, O, dm.sq, dm.fl);
                }
            } else {
                if constexpr (Eval::kIncremental) eval.make_move(P, O, dm.sq, dm.fl);
                child_sc = pvs_depth1_nws(
                    cP, cO, -alpha - 1, ply + 1, empties - 1, mpc_lvl, cfg, eval, ts,
                    dm.sq, dm.c_moves, mpc_probe_depth
                );
                if constexpr (Eval::kIncremental) eval.unmake_move(P, O, dm.sq, dm.fl);
            }
            if (std::abs(child_sc) >= SCORE_ABORT) {
                aborted = true;
                return true;
            }
            const int sc = -child_sc;
            if (sc > best) {
                best = sc;
                best_sq = dm.sq;
                if (best > alpha) {
                    ts.update_killer(ply, best_sq);
                    ts.update_countermove(ply, prev_sq, best_sq);
                    return true;
                }
            }
        }
        return false;
    }

    // Step 5: Dedicated zero-sort, TT-probe/store depth==2 NWS hot path.
    // Eliminates OrderedMove[36], move_order/sort, MPC/LMR checks, and uses zero-make d2->d1 chaining.
    template <bool SingleThread>
    [[gnu::noinline]]
    int pvs_depth2_nws_impl(uint64_t P, uint64_t O, int alpha, int ply, int empties,
                            uint8_t mpc_lvl, const SearchConfig& cfg, Eval& eval,
                            detail::ThreadState& ts,
                            uint8_t prev_sq = MOVE_NONE, uint64_t pre_moves = ~0ULL,
                            uint8_t mpc_probe_depth = 0, uint64_t pre_key = 0ULL,
                            bool tt_already_probed = false,
                            uint8_t pre_tt_m1 = MOVE_NONE,
                            uint8_t pre_tt_m2 = MOVE_NONE) noexcept {
        ++ts.nodes;
        if (check_abort_fast(ts.abort, ts.nodes)) return SCORE_ABORT;

        const int beta = alpha + 1;
        uint8_t tt_m1 = pre_tt_m1;
        uint8_t tt_m2 = pre_tt_m2;
        if (!tt_already_probed && pre_moves != 0ULL && cfg.d2_tt_probe) {
            const uint64_t key = (pre_key != 0ULL) ? pre_key : hash_board(P, O);
            TTData td{};
            if (tt_probe_fast(key, td, SingleThread)) {
                tt_m1 = td.best_move;
                tt_m2 = td.second_move;
                if (td.is_exact && td.mpc_level == 0 && td.depth >= empties) {
                    const int lo = (td.score_lo <= -SCORE_INF) ? -SCORE_INF : static_cast<int>(td.score_lo) * SCORE_UNIT;
                    const int hi = (td.score_hi >=  SCORE_INF) ?  SCORE_INF : static_cast<int>(td.score_hi) * SCORE_UNIT;
                    if (lo >= beta)  return lo;
                    if (hi <= alpha) return hi;
                    if (lo == hi)    return lo;
                } else if (!td.is_exact && td.depth >= 2 && td.mpc_level <= mpc_lvl) {
                    if (td.score_lo >= beta)  return td.score_lo;
                    if (td.score_hi <= alpha) return td.score_hi;
                    if (td.mpc_level == mpc_lvl && td.score_lo == td.score_hi) return td.score_lo;
                }
            }
        }

        const uint64_t moves = (pre_moves != ~0ULL) ? pre_moves : bb::get_moves(P, O);
        if (__builtin_expect(moves == 0ULL, 0)) {
            const uint64_t opp_moves = bb::get_moves(O, P);
            if (opp_moves == 0ULL) {
                return final_disc_diff(P, O) * SCORE_UNIT;
            }
            if constexpr (Eval::kIncremental) eval.make_pass();
            const int sc = pvs_depth2_nws_impl<SingleThread>(
                O, P, -alpha - 1, ply, empties, mpc_lvl, cfg, eval, ts,
                MOVE_NONE, opp_moves, mpc_probe_depth);
            if constexpr (Eval::kIncremental) eval.unmake_pass();
            if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
            return -sc;
        }

        [[maybe_unused]] detail::pre_inv_state_t<Eval> d2_st;
        if constexpr (!detail::needs_leaf_moves_v<Eval> && detail::has_d2_to_d1_v<Eval>) {
            eval.prepare_d2_state(d2_st);
        }

        sync_fg_margins(cfg, ts);
        if (__builtin_expect(cfg.static_mpc, 0) && cfg.mpc_enabled && mpc_ != nullptr && mpc_lvl > 0 &&
            mpc_probe_depth == 0 && empties > 2 &&
            std::abs(alpha) < SCORE_MAX && std::abs(beta) < SCORE_MAX) {
            int sm_ret = 0;
            if (d2_static_mpc_cut(P, O, moves, alpha, beta, ply, empties, prev_sq, cfg, eval, ts, d2_st, sm_ret)) {
                return sm_ret;
            }
        }

        int best = -SCORE_INF;
        uint8_t best_sq = MOVE_NONE;
        bool aborted = false;
        const bb::FlipContextHybrid fctx(P, O);

        auto search_child_d1 = [&](int sq, uint64_t fl, uint64_t cP, uint64_t cO, uint64_t c_moves) -> bool {
            int child_sc;
            if constexpr (!detail::needs_leaf_moves_v<Eval> && detail::has_d2_to_d1_v<Eval>) {
                if (__builtin_expect(c_moves != 0ULL, 1)) {
                    detail::pre_inv_state_t<Eval> child_d1_st;
                    eval.compute_d2_to_d1_state(d2_st, sq, fl, child_d1_st);
                    child_sc = pvs_depth1_nws(
                        cP, cO, -alpha - 1, ply + 1, empties - 1, mpc_lvl, cfg, eval, ts,
                        static_cast<uint8_t>(sq), c_moves, mpc_probe_depth, &child_d1_st
                    );
                } else {
                    if constexpr (Eval::kIncremental) eval.make_move(P, O, sq, fl);
                    child_sc = pvs_depth1_nws(
                        cP, cO, -alpha - 1, ply + 1, empties - 1, mpc_lvl, cfg, eval, ts,
                        static_cast<uint8_t>(sq), c_moves, mpc_probe_depth
                    );
                    if constexpr (Eval::kIncremental) eval.unmake_move(P, O, sq, fl);
                }
            } else {
                if constexpr (Eval::kIncremental) eval.make_move(P, O, sq, fl);
                child_sc = pvs_depth1_nws(
                    cP, cO, -alpha - 1, ply + 1, empties - 1, mpc_lvl, cfg, eval, ts,
                    static_cast<uint8_t>(sq), c_moves, mpc_probe_depth
                );
                if constexpr (Eval::kIncremental) eval.unmake_move(P, O, sq, fl);
            }

            if (std::abs(child_sc) >= SCORE_ABORT) {
                aborted = true;
                return true;
            }
            const int sc = -child_sc;
            if (sc > best) {
                best = sc;
                best_sq = static_cast<uint8_t>(sq);
                if (best > alpha) {
                    ts.update_killer(ply, best_sq);
                    ts.update_countermove(ply, prev_sq, best_sq);
                    return true;
                }
            }
            return false;
        };

        uint64_t rem = moves;
        bool cut = false;
        constexpr uint64_t kCorners = 0x8100000000000081ULL;
        const uint8_t k0 = ts.killers[ply & 63][0];
        const uint8_t cm = (prev_sq < 64) ? ts.countermoves[ply & 1][prev_sq] : MOVE_NONE;
        int phase = 0;
        uint64_t cur_mask = 0ULL;
        for (;;) {
            int sq;
            if (cur_mask != 0ULL) {
                sq = bb::ctz(cur_mask);
                cur_mask &= (cur_mask - 1ULL);
            } else if (phase == 0) {
                ++phase;
                if (tt_m1 < 64 && ((rem >> tt_m1) & 1ULL)) { rem &= ~(1ULL << tt_m1); sq = tt_m1; }
                else continue;
            } else if (phase == 1) {
                ++phase;
                if (tt_m2 < 64 && ((rem >> tt_m2) & 1ULL)) { rem &= ~(1ULL << tt_m2); sq = tt_m2; }
                else continue;
            } else if (phase == 2) {
                ++phase;
                cur_mask = rem & kCorners;
                rem &= ~cur_mask;
                continue;
            } else if (phase == 3) {
                ++phase;
                if (k0 < 64 && ((rem >> k0) & 1ULL)) { rem &= ~(1ULL << k0); sq = k0; }
                else continue;
            } else if (phase == 4) {
                ++phase;
                if (cm < 64 && ((rem >> cm) & 1ULL)) { rem &= ~(1ULL << cm); sq = cm; }
                else continue;
            } else if (phase == 5) {
                ++phase;
                const uint64_t r1 = rem & (rem - 1ULL);
                const uint64_t r2 = r1 & (r1 - 1ULL);
                const uint64_t r3 = r2 & (r2 - 1ULL);
                if (r3 == 0ULL && rem != 0ULL) { cur_mask = rem; rem = 0ULL; continue; }
                break;
            } else {
                break;
            }
            const uint64_t fl = fctx.calc_flip_unchecked(sq);
            const uint64_t cP = O ^ fl;
            if (cP == 0ULL) {
                best = SCORE_MAX;
                best_sq = static_cast<uint8_t>(sq);
                cut = true;
                break;
            }
            const uint64_t cO = P ^ fl ^ (1ULL << sq);
            if constexpr (detail::needs_leaf_moves_v<Eval>) {
                tt_.prefetch(hash_board(cP, cO));
            }
            const uint64_t c_moves = bb::get_moves(cP, cO);
            if (search_child_d1(sq, fl, cP, cO, c_moves)) {
                cut = true;
                break;
            }
        }

        if (!cut && rem != 0ULL) {
            if (d2_search_rest<SingleThread>(P, O, rem, alpha, ply, empties, mpc_lvl, prev_sq,
                                             mpc_probe_depth, fctx, d2_st, cfg, eval, ts,
                                             best, best_sq, aborted)) {
                cut = true;
            }
        }
        if (aborted) return SCORE_ABORT;
        return best;
    }

    int pvs_depth2_nws(uint64_t P, uint64_t O, int alpha, int ply, int empties,
                       uint8_t mpc_lvl, const SearchConfig& cfg, Eval& eval,
                       detail::ThreadState& ts,
                       uint8_t prev_sq = MOVE_NONE, uint64_t pre_moves = ~0ULL,
                       uint8_t mpc_probe_depth = 0, uint64_t pre_key = 0ULL,
                       bool tt_already_probed = false,
                       uint8_t pre_tt_m1 = MOVE_NONE,
                       uint8_t pre_tt_m2 = MOVE_NONE) noexcept {
        return (cfg.num_threads <= 1)
            ? pvs_depth2_nws_impl<true>(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                          prev_sq, pre_moves, mpc_probe_depth, pre_key,
                                          tt_already_probed, pre_tt_m1, pre_tt_m2)
            : pvs_depth2_nws_impl<false>(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                           prev_sq, pre_moves, mpc_probe_depth, pre_key,
                                           tt_already_probed, pre_tt_m1, pre_tt_m2);
    }

    template <bool SingleThread>
    [[gnu::noinline]]
    bool d3_try_mid_mpc(uint64_t P, uint64_t O, uint64_t moves, uint64_t key,
                        int alpha, int beta, int ply, int empties,
                        uint8_t mpc_lvl, uint8_t mpc_probe_depth, float mpc_t_override,
                        bool cut_node, const SearchConfig& cfg, Eval& eval,
                        detail::ThreadState& ts, uint8_t& tt_m1, uint8_t& tt_m1_depth,
                        int& out_ret) noexcept {
        MpcEntry me{};
        if (!mpc_->get_entry(ply, 3, me)) return false;
        constexpr int ds = 1;
        const uint8_t base_mid_lvl = resolve_midgame_mpc_level(cfg);
        float cur_mid_t = (mpc_lvl < base_mid_lvl)
            ? std::max(cfg.mpc_t_base, MpcTable::selectivity_t(mpc_lvl))
            : cfg.mpc_t_base;
        if (mpc_t_override > 0.0f) {
            cur_mid_t = std::max(cur_mid_t, mpc_t_override);
        }
        cur_mid_t += cfg.mid_mpc_d3_t_offset;

        const float s_0_to_ds = mpc_->mid_sigma_units(ply, ds, 0);
        const int gate_pad = static_cast<int>(std::ceil(cfg.mid_mpc_gate_k * s_0_to_ds));
        bool pass_stage1 = true;
        const bool ua_active = cfg.use_ua_mpc && (cfg.ua_mpc_strength > 0.0f) && mpc_->has_ua(false);
        const bool asym_mid_mpc = cfg.cut_asym_mpc && (mpc_probe_depth == 0) && (cfg.cut_mpc_t_delta > 0.0f);
        const float t_mid_beta = asym_mid_mpc
            ? (cut_node ? std::max(0.35f, cur_mid_t - cfg.cut_mpc_t_delta) : cur_mid_t)
            : cur_mid_t;
        const float t_mid_alpha = asym_mid_mpc
            ? (cur_mid_t + cfg.cut_mpc_t_delta)
            : cur_mid_t;
        int margin = 0;
        int margin_beta = 0;
        int margin_alpha = 0;
        auto compute_margins = [&](uint16_t sig) noexcept {
            if (!asym_mid_mpc) {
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
            const int min_m = static_cast<int>(std::floor(static_cast<float>(base_margin) * mpc_->ua_min_scale(false)));
            return (eval_sc1 >= beta)
                ? ((beta + min_m <= SCORE_MAX) && (eval_sc1 >= beta + min_m - gate_pad))
                : ((alpha - min_m >= -SCORE_MAX) && (eval_sc1 <= alpha - min_m + gate_pad));
        };

        eval::EvalOutput static_eo{0, 0};
        uint16_t leaf_sig_used = 0u;
        if constexpr (Eval::kHasSigma && detail::has_eval_score_only_v<Eval> && detail::has_eval_sigma_only_v<Eval>) {
            const int16_t sc_only = eval.evaluate_score_only(ply);
            static_eo = eval::EvalOutput{sc_only, 0u};
            if (!eval.use_sigma()) {
                leaf_sig_used = 0u;
                compute_margins(0u);
                if (ua_active && !check_stage1_ua(static_cast<int>(sc_only), margin)) {
                    pass_stage1 = false;
                }
            } else {
                const int eval_sc1 = static_cast<int>(sc_only);
                const float t_mid_min = asym_mid_mpc ? std::min(t_mid_beta, t_mid_alpha) : cur_mid_t;
                int min_margin = mpc_->calc_margin(me, t_mid_min, ply, empties, 1u, cfg.mpc_dyn_t, cfg.mpc_dyn_t_slope);
                if (ua_active) {
                    min_margin = static_cast<int>(std::floor(static_cast<float>(min_margin) * mpc_->ua_min_scale(false)));
                }
                const bool may_probe = (eval_sc1 >= beta)
                    ? ((beta + min_margin <= SCORE_MAX) && (eval_sc1 >= beta + min_margin - gate_pad))
                    : ((alpha - min_margin >= -SCORE_MAX) && (eval_sc1 <= alpha - min_margin + gate_pad));
                if (!may_probe) {
                    pass_stage1 = false;
                } else {
                    leaf_sig_used = eval.evaluate_sigma_only(ply);
                    static_eo.sigma = leaf_sig_used;
                    compute_margins(leaf_sig_used);
                }
            }
        } else {
            static_eo = eval.evaluate_with_moves(P, O, ply, moves);
            leaf_sig_used = Eval::kHasSigma ? static_eo.sigma : 0u;
            compute_margins(leaf_sig_used);
            if (ua_active && !check_stage1_ua(static_cast<int>(static_eo.score), margin)) {
                pass_stage1 = false;
            }
        }

        if (!pass_stage1) return false;

        if (ua_active) {
            const float ua_min = mpc_->ua_min_scale(false);
            const int eval_sc_chk = static_cast<int>(static_eo.score);
            const int m_chk = static_cast<int>(std::floor(
                static_cast<float>((eval_sc_chk >= beta) ? margin_beta : margin_alpha) * ua_min));
            const bool can_cut = (eval_sc_chk >= beta)
                ? ((beta + m_chk <= SCORE_MAX) && (eval_sc_chk >= beta + m_chk - gate_pad))
                : ((alpha - m_chk >= -SCORE_MAX) && (eval_sc_chk <= alpha - m_chk + gate_pad));
            if (!can_cut) return false;

            const float ua_scale_used = mpc_->calc_ua_scale(
                false, P, O,
                bb::popcount(moves), bb::popcount(bb::get_moves(O, P)),
                empties, static_eo.score, cfg.ua_mpc_strength);
            margin_beta  = static_cast<int>(std::ceil(static_cast<float>(margin_beta)  * ua_scale_used));
            margin_alpha = static_cast<int>(std::ceil(static_cast<float>(margin_alpha) * ua_scale_used));
            margin = std::min(margin_beta, margin_alpha);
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
                    const int sc = pvs_depth1_nws(P, O, probe_b - 1, ply, empties, 0, cfg, eval, ts,
                                                  MOVE_NONE, moves, next_probe_depth);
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
                    const int sc = pvs_depth1_nws(P, O, probe_a, ply, empties, 0, cfg, eval, ts,
                                                  MOVE_NONE, moves, next_probe_depth);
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

        if (mpc_done) {
            if (std::abs(mpc_ret) < SCORE_ABORT && cfg.mpc_tt_store && mpc_probe_depth == 0 && mpc_lvl > 0) {
                const int16_t lo = (mpc_ret >= beta)
                    ? static_cast<int16_t>(std::clamp(beta, -SCORE_MAX, SCORE_MAX))
                    : static_cast<int16_t>(-SCORE_INF);
                const int16_t hi = (mpc_ret >= beta)
                    ? static_cast<int16_t>(SCORE_INF)
                    : static_cast<int16_t>(std::clamp(alpha, -SCORE_MAX, SCORE_MAX));
