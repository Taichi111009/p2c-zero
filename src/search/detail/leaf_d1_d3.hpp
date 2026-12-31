// Responsibility: SearchEngine static eval helpers, FastGate margin sync, pvs_depth1/2/3_nws, and d3_try_mid_mpc.
// Included inside class SearchEngine<Eval>; complete member functions only.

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
                const int rc = eval.has_v3_pure_p10()
                    ? (use_fg
                        ? eval.template eval_d1_nws_batch_v3_pure<true, true>(
                              P, O, d1_st, ply + 1, alpha, fg_margin, tiers, n_tiers, ts.nodes, best, best_sq)
                        : eval.template eval_d1_nws_batch_v3_pure<false, true>(
                              P, O, d1_st, ply + 1, alpha, fg_margin, tiers, n_tiers, ts.nodes, best, best_sq))
                    : (use_fg
                        ? eval.template eval_d1_nws_batch_v3_pure<true, false>(
                              P, O, d1_st, ply + 1, alpha, fg_margin, tiers, n_tiers, ts.nodes, best, best_sq)
                        : eval.template eval_d1_nws_batch_v3_pure<false, false>(
                              P, O, d1_st, ply + 1, alpha, fg_margin, tiers, n_tiers, ts.nodes, best, best_sq));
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
                    const int fg_margin = ts.fg_margins[static_cast<size_t>(std::min(ply / 10, 5))];
                    static_sc = static_cast<int>(eval.eval_score_from_d2_state_lazy(
                        ply, d2_st, alpha - s_margin, beta + s_margin, fg_margin, moves));
                } else {
                    static_sc = static_cast<int>(eval.eval_score_from_d2_state(ply, d2_st, moves));
                }
            } else {
                static_sc = static_cast<int>(eval.eval_score_from_d2_state(ply, d2_st, moves));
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

