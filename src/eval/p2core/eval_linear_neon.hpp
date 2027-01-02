// Responsibility: evaluate_score_only, evaluate, evaluate_stateless, Lazy-NL FastGate, extract_indices.
// Included inside class P2CoreEvalBase; complete member functions only.

    // Score-only evaluation directly from current stack frame (zero STLF, zero VarStageTable)
    int16_t evaluate_score_only(int ply) const noexcept {
        const EvalFrame& cur = stack_[sp_];
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t v[kNumNeonRegs];
        if (cur.stm == 0u) {
            for (int k = 0; k < kNumNeonRegs; ++k) {
                v[k] = vld1q_u16(cur.idx + k * 8);
            }
        } else {
            const uint16_t* mp = tables().max_idx_arr.data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                v[k] = vsubq_u16(vld1q_u16(mp + off), vld1q_u16(cur.idx + off));
            }
        }
        return eval_score_from_regs(ply, v, cur.p_cnt, cur.o_cnt, cur.cur_P, cur.cur_O, cur.parity);
#else
        alignas(16) uint16_t eff[kNumPatterns];
        compute_current_eff(eff);
        return eval_score_from_eff(ply, eff, cur.p_cnt, cur.o_cnt, cur.cur_P, cur.cur_O, cur.parity);
#endif
    }

    // Sigma-only evaluation directly from current stack frame (avoids re-running 64-pattern score)
    uint16_t evaluate_sigma_only(int ply) const noexcept {
        if (!use_sigma_) return 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const EvalFrame& cur = stack_[sp_];
        uint16x8_t v[kNumNeonRegs];
        if (cur.stm == 0u) {
            for (int k = 0; k < kNumNeonRegs; ++k) {
                v[k] = vld1q_u16(cur.idx + k * 8);
            }
        } else {
            const uint16_t* mp = tables().max_idx_arr.data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                v[k] = vsubq_u16(vld1q_u16(mp + off), vld1q_u16(cur.idx + off));
            }
        }
        return compute_sigma_from_regs(ply, v);
#else
        alignas(16) uint16_t eff[kNumPatterns];
        compute_current_eff(eff);
        const uint8_t* vp  = weights_->var_ptr(stage_idx(ply));
        const auto&    tbl = tables();
        uint32_t var_sum = 0u;
        for (int i = 0; i < kVarInsts; ++i) {
            const uint8_t p = tbl.var_pat_idx[static_cast<size_t>(i)];
            var_sum += static_cast<uint32_t>(vp[tbl.var_off[static_cast<size_t>(i)] + eff[p]]);
        }
        if (var_sum == 0u) return 0u;
        const uint32_t lut_i = std::clamp<uint32_t>((var_sum + 4u) >> 3, 1u, 255u);
        return p2core_sqrt_lut()[lut_i];
#endif
    }

    // Score-only evaluation directly from a prepared d=2 state (zero re-inversion, zero STLF)
    int16_t eval_score_from_d2_state(int ply, const PreInvertedState& d2_st,
                                     uint64_t pre_my_moves = ~0ULL) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t v[kNumNeonRegs];
        for (int k = 0; k < kNumNeonRegs; ++k) {
            v[k] = vld1q_u16(d2_st.base + k * 8);
        }
        return eval_score_from_regs(ply, v, d2_st.my_discs, d2_st.opp_discs, d2_st.P, d2_st.O, d2_st.parity, pre_my_moves);
#else
        return eval_score_from_eff(ply, d2_st.base, d2_st.my_discs, d2_st.opp_discs, d2_st.P, d2_st.O, d2_st.parity, pre_my_moves);
#endif
    }

    // Phase E35-A: Two-stage Lazy-NL Static-MPC evaluation from prepared d=2 state (NEON == Scalar bit-exact)
    __attribute__((noinline))
    int16_t eval_score_from_d2_state_lazy(int ply, const PreInvertedState& d2_st,
                                          int cut_lo, int cut_hi, int fg_margin,
                                          uint64_t pre_my_moves = ~0ULL) const noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            if (ds32_pure_ptr_ != nullptr) {
                const int st_id = stage_idx(ply);
                const auto& tab = active_stage(st_id);
                const StageMetaV3& meta = stage_meta_v3_[static_cast<size_t>(st_id)];
#if defined(__ARM_NEON) || defined(__aarch64__)
                int32_t total_q3 = v3_linear_q3_from_regs_8(
                    tab,
                    vld1q_u16(d2_st.base + 0),  vld1q_u16(d2_st.base + 8),
                    vld1q_u16(d2_st.base + 16), vld1q_u16(d2_st.base + 24),
                    vld1q_u16(d2_st.base + 32), vld1q_u16(d2_st.base + 40),
                    vld1q_u16(d2_st.base + 48), vld1q_u16(d2_st.base + 56),
                    d2_st.my_discs, &meta);
#else
                int32_t total_q3 = v3_linear_q3_from_eff(tab, d2_st.base, d2_st.my_discs);
#endif
                const int32_t m1 = std::max(0, fg_margin);
                const int32_t m0 = m1 + meta.glob_pad;
                const int32_t pat_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                if (pat_sc <= cut_lo - m0 || pat_sc >= cut_hi + m0 ||
                    (pat_sc >= cut_lo + m0 && pat_sc <= cut_hi - m0)) {
                    return static_cast<int16_t>(pat_sc);
                }
                uint8_t pot_idx = 32u, stab_idx = 16u;
#if defined(__ARM_NEON) || defined(__aarch64__)
                compute_pot_and_estab_idx_neon(d2_st.P, d2_st.O, pot_idx, stab_idx);
#else
                compute_pot_and_estab_idx_scalar(d2_st.P, d2_st.O, pot_idx, stab_idx);
#endif
                total_q3 += static_cast<int32_t>(meta.parity_lut[d2_st.parity])
                          + static_cast<int32_t>(meta.potmob_diff[pot_idx])
                          + static_cast<int32_t>(meta.edge_stab_diff[stab_idx]);
                const int32_t lin_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                if (lin_sc <= cut_lo - m1 || lin_sc >= cut_hi + m1 ||
                    (lin_sc >= cut_lo + m1 && lin_sc <= cut_hi - m1)) {
                    return static_cast<int16_t>(lin_sc);
                }
                if (((ds32_stage_mask_ >> st_id) & 1ULL) != 0ULL) {
#if defined(__ARM_NEON) || defined(__aarch64__)
                    if (__builtin_expect(ds32_l2_ptr_ != nullptr, 0)) {
                        total_q3 += eval_ds32_l2_pure_q3_from_regs<true>(
                            *ds32_pure_ptr_, *ds32_l2_ptr_, st_id,
                            vreinterpretq_u64_u16(vld1q_u16(d2_st.base + 0)),
                            vreinterpretq_u64_u16(vld1q_u16(d2_st.base + 8)),
                            vreinterpretq_u64_u16(vld1q_u16(d2_st.base + 32)),
                            vreinterpretq_u64_u16(vld1q_u16(d2_st.base + 40)),
                            pack_ds_meta(d2_st.my_discs, d2_st.parity, pot_idx, stab_idx, 0u, 0u, ds32_has_lin_mob_),
                            d2_st.P, d2_st.O, pre_my_moves);
                    } else {
                        total_q3 += eval_ds32_pure_q3_from_regs<true>(
                            *ds32_pure_ptr_, st_id,
                            vreinterpretq_u64_u16(vld1q_u16(d2_st.base + 0)),
                            vreinterpretq_u64_u16(vld1q_u16(d2_st.base + 8)),
                            vreinterpretq_u64_u16(vld1q_u16(d2_st.base + 32)),
                            vreinterpretq_u64_u16(vld1q_u16(d2_st.base + 40)),
                            pack_ds_meta(d2_st.my_discs, d2_st.parity, pot_idx, stab_idx, 0u, 0u, ds32_has_lin_mob_),
                            d2_st.P, d2_st.O, pre_my_moves);
                    }
#else
                    uint8_t my_mob = 0u, opp_mob = 0u;
                    if (ds32_pure_ptr_->use_exact_mob != 0u) {
                        const uint64_t my_mv = (pre_my_moves != ~0ULL) ? pre_my_moves : bb::get_moves(d2_st.P, d2_st.O);
                        my_mob  = mob_idx(my_mv);
                        opp_mob = mob_idx(bb::get_moves(d2_st.O, d2_st.P));
                    }
                    total_q3 += eval_dual_screlu_q3_from_eff(
                        *ds32_pure_ptr_, st_id, d2_st.base, d2_st.my_discs, d2_st.parity, pot_idx, stab_idx, my_mob, opp_mob,
                        static_cast<const void*>(nullptr), ds32_l2_ptr_);
#endif
                }
                return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
            }
        }
        return eval_score_from_d2_state_lazy_slow(ply, d2_st, cut_lo, cut_hi, fg_margin, pre_my_moves);
    }

    __attribute__((noinline))
    int16_t eval_score_from_d2_state_lazy_slow(int ply, const PreInvertedState& d2_st,
                                               int cut_lo, int cut_hi, int fg_margin,
                                               uint64_t pre_my_moves = ~0ULL) const noexcept {
        if constexpr (PatternVer >= 3) {
            const bool use_ds   = use_nl_head_ && weights_->has_dual_screlu();
            const bool use_fm8  = use_nl_head_ && !use_ds && weights_->has_folded_fm8();
            const bool use_fm16 = use_nl_head_ && !use_ds && !use_fm8 && weights_->has_folded_fm16();
            if (use_ds || use_fm8 || use_fm16) {
                const int st_id = stage_idx(ply);
                const auto& tab = active_stage(st_id);
#if defined(__ARM_NEON) || defined(__aarch64__)
                uint16x8_t v[kNumNeonRegs];
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    v[k] = vld1q_u16(d2_st.base + k * 8);
                }
                int32_t total_q3 = v3_linear_q3_from_regs(tab, v, d2_st.my_discs);
#else
                int32_t total_q3 = v3_linear_q3_from_eff(tab, d2_st.base, d2_st.my_discs);
#endif
                const int32_t m1 = std::max(0, fg_margin);
                const int32_t m0 = m1 + stage_max_glob_units_[static_cast<size_t>(st_id)];
                const int32_t pat_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                if (pat_sc <= cut_lo - m0 || pat_sc >= cut_hi + m0 ||
                    (pat_sc >= cut_lo + m0 && pat_sc <= cut_hi - m0)) {
                    return static_cast<int16_t>(pat_sc);
                }
                uint8_t pot_idx = 32u, stab_idx = 16u;
#if defined(__ARM_NEON) || defined(__aarch64__)
                compute_pot_and_estab_idx_neon(d2_st.P, d2_st.O, pot_idx, stab_idx);
#else
                compute_pot_and_estab_idx_scalar(d2_st.P, d2_st.O, pot_idx, stab_idx);
#endif
                total_q3 += static_cast<int32_t>(tab.parity_lut[d2_st.parity])
                          + static_cast<int32_t>(tab.potmob_diff[pot_idx])
                          + static_cast<int32_t>(tab.edge_stab_diff[stab_idx]);
                const int32_t lin_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                if (lin_sc <= cut_lo - m1 || lin_sc >= cut_hi + m1 ||
                    (lin_sc >= cut_lo + m1 && lin_sc <= cut_hi - m1)) {
                    return static_cast<int16_t>(lin_sc);
                }
#if defined(__ARM_NEON) || defined(__aarch64__)
                if (use_ds) {
                    auto run_ds = [&](const auto& ds) noexcept -> int32_t {
                        uint8_t my_mob = 0u, opp_mob = 0u;
                        if (ds.use_exact_mob != 0u) {
                            const uint64_t my_mv = (pre_my_moves != ~0ULL) ? pre_my_moves : bb::get_moves(d2_st.P, d2_st.O);
                            my_mob  = mob_idx(my_mv);
                            opp_mob = mob_idx(bb::get_moves(d2_st.O, d2_st.P));
                        }
                        return eval_dual_screlu_q3_from_regs(
                            ds, st_id, v, d2_st.my_discs, d2_st.parity, pot_idx, stab_idx, my_mob, opp_mob,
                            weights_->ds_pat_ext_ptr(), weights_->ds_l2_ptr());
                    };
                    if (weights_->has_dual_screlu_p10()) {
                        const auto& ds = weights_->ds_p10_table[0];
                        if (ds.stage_enabled[st_id] != 0u) {
                            uint8_t my_mob = 0u, opp_mob = 0u;
                            if (ds.use_exact_mob != 0u) {
                                const uint64_t my_mv = (pre_my_moves != ~0ULL) ? pre_my_moves : bb::get_moves(d2_st.P, d2_st.O);
                                my_mob  = mob_idx(my_mv);
                                opp_mob = mob_idx(bb::get_moves(d2_st.O, d2_st.P));
                            }
                            if (rt_v3_ && rt_v3_->p10_luts) {
                                total_q3 += eval_ds32_p10_pure_q3_from_regs(
                                    ds, st_id, v[0], v[1], v[4], v[5], v[6], *rt_v3_->p10_luts,
                                    pack_ds_meta(d2_st.my_discs, d2_st.parity, pot_idx, stab_idx, my_mob, opp_mob, true));
                            } else {
                                total_q3 += eval_ds32_p10_q3_from_eff(
                                    ds, st_id, d2_st.base, d2_st.my_discs, d2_st.parity, pot_idx, stab_idx, my_mob, opp_mob);
                            }
                        }
                    } else if (weights_->has_dual_screlu32()) {
                        if (rt_v3_ && !rt_v3_->ds32.empty()) {
                            const auto& ds = rt_v3_->ds32[0];
                            if (ds.stage_enabled[st_id] != 0u) {
                                const auto* l2p = weights_->ds_l2_ptr();
                                if (l2p != nullptr) {
                                    total_q3 += eval_ds32_l2_pure_q3_from_regs<true>(
                                        ds, *l2p, st_id,
                                        vreinterpretq_u64_u16(v[0]), vreinterpretq_u64_u16(v[1]),
                                        vreinterpretq_u64_u16(v[4]), vreinterpretq_u64_u16(v[5]),
                                        pack_ds_meta(d2_st.my_discs, d2_st.parity, pot_idx, stab_idx, 0u, 0u, true),
                                        d2_st.P, d2_st.O, pre_my_moves);
                                } else {
                                    total_q3 += eval_ds32_pure_q3_from_regs<true>(
                                        ds, st_id,
                                        vreinterpretq_u64_u16(v[0]), vreinterpretq_u64_u16(v[1]),
                                        vreinterpretq_u64_u16(v[4]), vreinterpretq_u64_u16(v[5]),
                                        pack_ds_meta(d2_st.my_discs, d2_st.parity, pot_idx, stab_idx, 0u, 0u, true),
                                        d2_st.P, d2_st.O, pre_my_moves);
                                }
                            }
                        } else {
                            total_q3 += run_ds(weights_->ds_table32[0]);
                        }
                    } else {
                        total_q3 += run_ds(weights_->ds_table[0]);
                    }
                } else if (use_fm8) {
                    total_q3 += eval_folded_fm_q3_from_regs(
                        weights_->fm_table[0], st_id, v, d2_st.my_discs, d2_st.parity, pot_idx, stab_idx,
                        weights_->fm_v2_ptr8());
                } else {
                    total_q3 += eval_folded_fm_q3_from_regs(
                        weights_->fm_table[0], st_id, v, d2_st.my_discs, d2_st.parity, pot_idx, stab_idx,
                        weights_->fm_v2_ptr16());
                }
#else
                if (use_ds) {
                    auto run_ds = [&](const auto& ds) noexcept -> int32_t {
                        uint8_t my_mob = 0u, opp_mob = 0u;
                        if (ds.use_exact_mob != 0u) {
                            const uint64_t my_mv = (pre_my_moves != ~0ULL) ? pre_my_moves : bb::get_moves(d2_st.P, d2_st.O);
                            my_mob  = mob_idx(my_mv);
                            opp_mob = mob_idx(bb::get_moves(d2_st.O, d2_st.P));
                        }
                        return eval_dual_screlu_q3_from_eff(
                            ds, st_id, d2_st.base, d2_st.my_discs, d2_st.parity, pot_idx, stab_idx, my_mob, opp_mob,
                            weights_->ds_pat_ext_ptr(), weights_->ds_l2_ptr());
                    };
                    if (weights_->has_dual_screlu_p10()) {
                        const auto& ds = weights_->ds_p10_table[0];
                        uint8_t my_mob = 0u, opp_mob = 0u;
                        if (ds.use_exact_mob != 0u) {
                            const uint64_t my_mv = (pre_my_moves != ~0ULL) ? pre_my_moves : bb::get_moves(d2_st.P, d2_st.O);
                            my_mob  = mob_idx(my_mv);
                            opp_mob = mob_idx(bb::get_moves(d2_st.O, d2_st.P));
                        }
                        total_q3 += eval_ds32_p10_q3_from_eff(
                            ds, st_id, d2_st.base, d2_st.my_discs, d2_st.parity, pot_idx, stab_idx, my_mob, opp_mob);
                    } else {
                        total_q3 += weights_->has_dual_screlu32()
                            ? run_ds(weights_->ds_table32[0])
                            : run_ds(weights_->ds_table[0]);
                    }
                } else if (use_fm8) {
                    total_q3 += eval_folded_fm_q3_from_eff(
                        weights_->fm_table[0], st_id, d2_st.base, d2_st.my_discs, d2_st.parity, pot_idx, stab_idx,
                        weights_->fm_v2_ptr8());
                } else {
                    total_q3 += eval_folded_fm_q3_from_eff(
                        weights_->fm_table[0], st_id, d2_st.base, d2_st.my_discs, d2_st.parity, pot_idx, stab_idx,
                        weights_->fm_v2_ptr16());
                }
#endif
                return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
            }
        }
        (void)cut_lo; (void)cut_hi; (void)fg_margin;
        return eval_score_from_d2_state(ply, d2_st, pre_my_moves);
    }

    EvalOutput evaluate_with_moves(uint64_t /*P*/, uint64_t /*O*/, int ply,
                                   uint64_t mP_known) const noexcept {
        if (!use_sigma_) {
            const EvalFrame& cur = stack_[sp_];
#if defined(__ARM_NEON) || defined(__aarch64__)
            uint16x8_t v[kNumNeonRegs];
            if (cur.stm == 0u) {
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    v[k] = vld1q_u16(cur.idx + k * 8);
                }
            } else {
                const uint16_t* mp = tables().max_idx_arr.data();
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    const int off = k * 8;
                    v[k] = vsubq_u16(vld1q_u16(mp + off), vld1q_u16(cur.idx + off));
                }
            }
            return EvalOutput{eval_score_from_regs(ply, v, cur.p_cnt, cur.o_cnt, cur.cur_P, cur.cur_O, cur.parity, mP_known), 0u};
#else
            alignas(16) uint16_t eff[kNumPatterns];
            compute_current_eff(eff);
            return EvalOutput{eval_score_from_eff(ply, eff, cur.p_cnt, cur.o_cnt, cur.cur_P, cur.cur_O, cur.parity, mP_known), 0u};
#endif
        }
        const EvalFrame& cur = stack_[sp_];
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t v[kNumNeonRegs];
        if (cur.stm == 0u) {
            for (int k = 0; k < kNumNeonRegs; ++k) {
                v[k] = vld1q_u16(cur.idx + k * 8);
            }
        } else {
            const uint16_t* mp = tables().max_idx_arr.data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                v[k] = vsubq_u16(vld1q_u16(mp + off), vld1q_u16(cur.idx + off));
            }
        }
        return eval_full_with_sigma_from_regs(ply, v, cur.p_cnt, cur.o_cnt, cur.cur_P, cur.cur_O, cur.parity, mP_known);
#else
        alignas(16) uint16_t eff[kNumPatterns];
        compute_current_eff(eff);
        return eval_full_with_sigma(ply, eff, cur.p_cnt, cur.o_cnt, cur.cur_P, cur.cur_O, cur.parity, mP_known);
#endif
    }

    EvalOutput evaluate(uint64_t P, uint64_t O, int ply) const noexcept {
        return evaluate_with_moves(P, O, ply, ~0ULL);
    }

    EvalOutput evaluate_stateless(uint64_t P, uint64_t O, int ply) const noexcept {
        alignas(16) uint16_t eff[kNumPatterns];
        extract_indices_with_tables(P, O, eff, active_tables());
        const uint8_t p_cnt = kHasSurplus ? static_cast<uint8_t>(bb::popcount(P)) : 0u;
        const uint8_t o_cnt = kHasGlobalFeats ? static_cast<uint8_t>(bb::popcount(O)) : 0u;
        const uint8_t pmask = kHasGlobalFeats ? quad_parity_mask(P, O) : 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t v[kNumNeonRegs];
        for (int k = 0; k < kNumNeonRegs; ++k) {
            v[k] = vld1q_u16(eff + k * 8);
        }
        if (!use_sigma_) {
            return EvalOutput{eval_score_from_regs(ply, v, p_cnt, o_cnt, P, O, pmask), 0u};
        }
        return eval_full_with_sigma_from_regs(ply, v, p_cnt, o_cnt, P, O, pmask);
#else
        if (!use_sigma_) {
            return EvalOutput{eval_score_from_eff(ply, eff, p_cnt, o_cnt, P, O, pmask), 0u};
        }
        return eval_full_with_sigma(ply, eff, p_cnt, o_cnt, P, O, pmask);
#endif
    }

    // Pure-scalar (zero-NEON) reference evaluation for bit-exactness verification.
    EvalOutput evaluate_scalar_ref(uint64_t P, uint64_t O, int ply) const noexcept {
        uint8_t trit[64]{};
        for (int sq = 0; sq < 64; ++sq) {
            if ((P >> sq) & 1ULL)      trit[sq] = 0u;
            else if ((O >> sq) & 1ULL) trit[sq] = 2u;
            else                       trit[sq] = 1u;
        }
        const auto& tbl = tables();
        uint16_t eff[kNumPatterns]{};
        if constexpr (CanonD4) {
            for (int p = 0; p < kNumPatterns; ++p) {
                const auto& pd = tbl.pats[static_cast<size_t>(p)];
                uint32_t idx = 0u;
                for (int c = 0; c < static_cast<int>(pd.num_cells); ++c) {
                    idx += static_cast<uint32_t>(trit[pd.cells[c]]) *
                           static_cast<uint32_t>(tbl.delta_pow3[pd.cells[c]][static_cast<size_t>(p)]);
                }
                eff[p] = static_cast<uint16_t>(idx);
            }
        } else {
            for (int p = 0; p < kNumPatterns; ++p) {
                const auto& pd = tbl.pats[static_cast<size_t>(p)];
                uint32_t idx = 0u;
                uint32_t pw  = 1u;
                for (int c = 0; c < static_cast<int>(pd.num_cells); ++c) {
                    idx += static_cast<uint32_t>(trit[pd.cells[c]]) * pw;
                    pw *= 3u;
                }
                eff[p] = static_cast<uint16_t>(idx);
            }
        }

        const uint8_t disc_p = kHasSurplus ? static_cast<uint8_t>(bb::popcount(P)) : 0u;
        const uint8_t disc_o = kHasGlobalFeats ? static_cast<uint8_t>(bb::popcount(O)) : 0u;
        const uint8_t pmask  = kHasGlobalFeats ? quad_parity_mask(P, O) : 0u;
        const auto&   tab    = [&]() -> const auto& {
            if constexpr (CanonD4) return weights_->canon_stages[static_cast<size_t>(stage_idx(ply))];
            else return weights_->stages[static_cast<size_t>(stage_idx(ply))];
        }();

        int16_t sc = 0;
        if constexpr (PatternVer >= 3) {
            int32_t total_q3 = v3_linear_q3_from_eff(tab, eff, disc_p);
            uint8_t pot_idx = 32u, stab_idx = 16u;
            compute_pot_and_estab_idx_scalar(P, O, pot_idx, stab_idx);
            total_q3 += static_cast<int32_t>(tab.parity_lut[pmask])
                      + static_cast<int32_t>(tab.potmob_diff[pot_idx])
                      + static_cast<int32_t>(tab.edge_stab_diff[stab_idx]);
            if (use_nl_head_) {
                if (weights_->has_dual_screlu()) {
                    if (weights_->has_dual_screlu_p10()) {
                        const auto& ds = weights_->ds_p10_table[0];
                        uint8_t my_mob = 0u, opp_mob = 0u;
                        if (ds.use_exact_mob != 0u) {
                            my_mob  = mob_idx(bb::get_moves(P, O));
                            opp_mob = mob_idx(bb::get_moves(O, P));
                        }
                        total_q3 += eval_ds32_p10_q3_from_eff(
                            ds, stage_idx(ply), eff, disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob);
                    } else {
                        auto run_ds = [&](const auto& ds) noexcept -> int32_t {
                            uint8_t my_mob = 0u, opp_mob = 0u;
                            if (ds.use_exact_mob != 0u) {
                                my_mob  = mob_idx(bb::get_moves(P, O));
                                opp_mob = mob_idx(bb::get_moves(O, P));
                            }
                            return eval_dual_screlu_q3_from_eff(
                                ds, stage_idx(ply), eff, disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob,
                                weights_->ds_pat_ext_ptr(), weights_->ds_l2_ptr());
                        };
                        total_q3 += weights_->has_dual_screlu32()
                            ? run_ds(weights_->ds_table32[0])
                            : run_ds(weights_->ds_table[0]);
                    }
                } else if (weights_->has_folded_fm8()) {
                    total_q3 += eval_folded_fm_q3_from_eff(
                        weights_->fm_table[0], stage_idx(ply), eff, disc_p, pmask, pot_idx, stab_idx,
                        weights_->fm_v2_ptr8());
                } else if (weights_->has_folded_fm16()) {
                    total_q3 += eval_folded_fm_q3_from_eff(
                        weights_->fm_table[0], stage_idx(ply), eff, disc_p, pmask, pot_idx, stab_idx,
                        weights_->fm_v2_ptr16());
                } else if constexpr (kHasQuadBilinear) {
                    if (tab.qb_enabled) {
                        total_q3 += eval_quad_bilinear_q3(tab, eff, pmask, disc_p, disc_o);
                    }
                }
            }
            sc = static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        } else {
            const int16_t*  wp = tab.w;
            const uint32_t* wo = tbl.w_off.data();
            int32_t g[kNumGroups]{};
            int32_t total_q3 = tab.linear_bias;
            if constexpr (kHasSurplus) {
                total_q3 += static_cast<int32_t>(tab.surplus[disc_p]);
            }
            for (int grp = 0; grp < kNumGroups; ++grp) {
                const int base = grp * kGroupSize;
                int32_t gs = 0;
                for (int k = 0; k < kGroupSize; ++k) {
                    gs += static_cast<int32_t>(wp[wo[base + k] + eff[base + k]]);
                }
                g[grp] = gs;
                total_q3 += gs;
            }
            if (use_nl_head_ && tab.nl_enabled) {
                int16_t x[kNumGroups]{};
                for (int k = 0; k < kNumGroups; ++k) {
                    x[k] = static_cast<int16_t>(std::clamp<int32_t>(asr32<7>(g[k] + 64), -255, 255));
                }
                int32_t nl_q3 = 0;
                for (int j = 0; j < kNlHidden; ++j) {
                    int32_t z = tab.nl_b1[j];
                    for (int k = 0; k < kNumGroups; ++k) {
                        z += static_cast<int32_t>(tab.nl_w1[j][k]) * static_cast<int32_t>(x[k]);
                    }
                    const int32_t a = std::clamp<int32_t>(asr32<8>(z), 0, 127);
                    const int32_t s = (a * a) >> 3;
                    nl_q3 += static_cast<int32_t>(tab.nl_w2[j]) * s;
                }
                total_q3 += asr32<4>(nl_q3 + 8);
            }
            sc = static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        }

        uint16_t sig = 0u;
        if (use_sigma_) {
            const uint8_t* vp = weights_->var_ptr(stage_idx(ply));
            uint32_t var_sum = 0u;
            for (int i = 0; i < kVarInsts; ++i) {
                const uint8_t p = tbl.var_pat_idx[static_cast<size_t>(i)];
                var_sum += static_cast<uint32_t>(vp[tbl.var_off[static_cast<size_t>(i)] + eff[p]]);
            }
            if (var_sum > 0u) {
                const uint32_t lut_i = std::clamp<uint32_t>((var_sum + 4u) >> 3, 1u, 255u);
                sig = p2core_sqrt_lut()[lut_i];
            }
        }
        return EvalOutput{sc, sig};
    }

    EvalOutput evaluate_stateless_fast(uint64_t P, uint64_t O, int ply) const noexcept {
        alignas(16) uint16_t eff[kNumPatterns];
        extract_indices(P, O, eff);
        const uint8_t p_cnt = kHasSurplus ? static_cast<uint8_t>(bb::popcount(P)) : 0u;
        return EvalOutput{eval_linear_from_eff(ply, eff, p_cnt), 0u};
    }

    EvalOutput evaluate_lazy_with_moves(uint64_t P, uint64_t O, int ply,
                                        uint64_t mP_known,
                                        int alpha, int beta, int margin,
                                        bool& out_lazy_hit) const noexcept {
        if constexpr (PatternVer >= 3) {
            if (use_nl_head_) {
                const EvalFrame& cur = stack_[sp_];
#if defined(__ARM_NEON) || defined(__aarch64__)
                uint16x8_t v[kNumNeonRegs];
                if (cur.stm == 0u) {
                    for (int k = 0; k < kNumNeonRegs; ++k) {
                        v[k] = vld1q_u16(cur.idx + k * 8);
                    }
                } else {
                    const uint16_t* mp = tables().max_idx_arr.data();
                    for (int k = 0; k < kNumNeonRegs; ++k) {
                        const int off = k * 8;
                        v[k] = vsubq_u16(vld1q_u16(mp + off), vld1q_u16(cur.idx + off));
                    }
                }
                const int16_t sc = eval_score_from_regs_lazy(
                    ply, v, cur.p_cnt, cur.o_cnt, cur.cur_P, cur.cur_O, cur.parity,
                    alpha, beta, margin, out_lazy_hit, mP_known);
                if (out_lazy_hit) return EvalOutput{sc, 0u};
                const uint16_t sig = use_sigma_ ? compute_sigma_from_regs(ply, v) : 0u;
                return EvalOutput{sc, sig};
#else
                alignas(16) uint16_t eff[kNumPatterns];
                compute_current_eff(eff);
                const int16_t sc = eval_score_from_eff_lazy(
                    ply, eff, cur.p_cnt, cur.o_cnt, cur.cur_P, cur.cur_O, cur.parity,
                    alpha, beta, margin, out_lazy_hit, mP_known);
                if (out_lazy_hit) return EvalOutput{sc, 0u};
                uint16_t sig = 0u;
                if (use_sigma_) {
                    const auto& tbl = tables();
                    const uint8_t* vp = weights_->var_ptr(stage_idx(ply));
                    uint32_t var_sum = 0u;
                    for (int i = 0; i < kVarInsts; ++i) {
                        const uint8_t p = tbl.var_pat_idx[static_cast<size_t>(i)];
                        var_sum += static_cast<uint32_t>(vp[tbl.var_off[static_cast<size_t>(i)] + eff[p]]);
                    }
                    if (var_sum > 0u) {
                        const uint32_t lut_i = std::clamp<uint32_t>((var_sum + 4u) >> 3, 1u, 255u);
                        sig = p2core_sqrt_lut()[lut_i];
                    }
                }
                return EvalOutput{sc, sig};
#endif
            }
        }
        (void)alpha; (void)beta; (void)margin;
        out_lazy_hit = false;
        return evaluate_with_moves(P, O, ply, mP_known);
    }

    EvalOutput evaluate_lazy(uint64_t P, uint64_t O, int ply,
                             int alpha, int beta, int margin,
                             bool& out_lazy_hit) const noexcept {
        return evaluate_lazy_with_moves(P, O, ply, ~0ULL, alpha, beta, margin, out_lazy_hit);
    }

    // Helper for training / diagnostics: extract exact 64 effective indices from (P, O)
    static void extract_indices_with_tables(uint64_t P, uint64_t O, uint16_t out_eff[kNumPatterns],
                                            const PatternTables& tbl) noexcept {
        for (int p = 0; p < kNumPatterns; ++p) {
            out_eff[p] = static_cast<uint16_t>(tbl.pats[static_cast<size_t>(p)].empty_idx);
        }
        uint64_t m = P;
        while (m) {
            const int sq = __builtin_ctzll(m);
            m &= (m - 1ULL);
            const uint8_t cnt = tbl.sq_count[static_cast<size_t>(sq)];
            const auto& lst   = tbl.sq_updates[static_cast<size_t>(sq)];
            for (uint8_t i = 0; i < cnt; ++i) {
                out_eff[lst[i].pat] = static_cast<uint16_t>(out_eff[lst[i].pat] - lst[i].pow3);
            }
        }
        m = O;
        while (m) {
            const int sq = __builtin_ctzll(m);
            m &= (m - 1ULL);
            const uint8_t cnt = tbl.sq_count[static_cast<size_t>(sq)];
            const auto& lst   = tbl.sq_updates[static_cast<size_t>(sq)];
            for (uint8_t i = 0; i < cnt; ++i) {
                out_eff[lst[i].pat] = static_cast<uint16_t>(out_eff[lst[i].pat] + lst[i].pow3);
            }
        }
    }

    static void extract_indices(uint64_t P, uint64_t O, uint16_t out_eff[kNumPatterns]) noexcept {
        extract_indices_with_tables(P, O, out_eff, tables());
    }

private:
    static void apply_move_delta_copy(const uint16_t* src, uint16_t* dst,
                                      int sq, uint64_t flipped, bool add_dir,
                                      uint8_t& out_nf,
                                      const PatternTables& tbl = kTables) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        const uintptr_t tbl_base = reinterpret_cast<uintptr_t>(tbl.delta_pow3.data());
        const uintptr_t tbl_x2_base = reinterpret_cast<uintptr_t>(tbl.delta_pow3_x2.data());
        constexpr uintptr_t kRowBytes = sizeof(tbl.delta_pow3[0]);
        const uint16_t* dp_sq = reinterpret_cast<const uint16_t*>(tbl_base + static_cast<uintptr_t>(sq) * kRowBytes);
        const uint64_t f0 = ctz_or_64(flipped);
        const uint64_t f1_mask = flipped & (flipped - 1ULL);
        const uint64_t f1 = ctz_or_64(f1_mask);
        uint64_t f2_mask = f1_mask & (f1_mask - 1ULL);
        const uint16_t* dp2_0 = reinterpret_cast<const uint16_t*>(tbl_x2_base + static_cast<uintptr_t>(f0) * kRowBytes);
        const uint16_t* dp2_1 = reinterpret_cast<const uint16_t*>(tbl_x2_base + static_cast<uintptr_t>(f1) * kRowBytes);
        uint16x8_t d[kNumNeonRegs];
        for (int k = 0; k < kNumNeonRegs; ++k) {
            const int off = k * 8;
            d[k] = vaddq_u16(vld1q_u16(dp_sq + off),
                             vaddq_u16(vld1q_u16(dp2_0 + off), vld1q_u16(dp2_1 + off)));
        }
        out_nf = static_cast<uint8_t>((flipped != 0ULL) + (f1_mask != 0ULL));
        if (__builtin_expect(f2_mask != 0ULL, 0)) {
            out_nf = static_cast<uint8_t>(2 + __builtin_popcountll(f2_mask));
            do {
                const int fsq = __builtin_ctzll(f2_mask);
                f2_mask &= (f2_mask - 1ULL);
                const uint16_t* dp2 = reinterpret_cast<const uint16_t*>(tbl_x2_base + static_cast<uintptr_t>(fsq) * kRowBytes);
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    d[k] = vaddq_u16(d[k], vld1q_u16(dp2 + k * 8));
                }
            } while (f2_mask);
        }
        if (add_dir) {
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                vst1q_u16(dst + off, vaddq_u16(vld1q_u16(src + off), d[k]));
            }
        } else {
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                vst1q_u16(dst + off, vsubq_u16(vld1q_u16(src + off), d[k]));
            }
        }
#else
        std::memcpy(dst, src, kNumPatterns * sizeof(uint16_t));
        const uint8_t cnt = tbl.sq_count[static_cast<size_t>(sq)];
        const auto& lst   = tbl.sq_updates[static_cast<size_t>(sq)];
        uint8_t nf = 0u;
        if (add_dir) {
            for (uint8_t i = 0; i < cnt; ++i) {
                dst[lst[i].pat] = static_cast<uint16_t>(dst[lst[i].pat] + lst[i].pow3);
            }
            uint64_t f = flipped;
            while (f) {
                const int fsq = __builtin_ctzll(f);
                f &= (f - 1ULL);
                ++nf;
                const uint8_t fcnt = tbl.sq_count[static_cast<size_t>(fsq)];
                const auto& flst   = tbl.sq_updates[static_cast<size_t>(fsq)];
                for (uint8_t i = 0; i < fcnt; ++i) {
                    dst[flst[i].pat] = static_cast<uint16_t>(dst[flst[i].pat] + (flst[i].pow3 << 1));
                }
            }
        } else {
            for (uint8_t i = 0; i < cnt; ++i) {
                dst[lst[i].pat] = static_cast<uint16_t>(dst[lst[i].pat] - lst[i].pow3);
            }
            uint64_t f = flipped;
            while (f) {
                const int fsq = __builtin_ctzll(f);
                f &= (f - 1ULL);
                ++nf;
                const uint8_t fcnt = tbl.sq_count[static_cast<size_t>(fsq)];
                const auto& flst   = tbl.sq_updates[static_cast<size_t>(fsq)];
                for (uint8_t i = 0; i < fcnt; ++i) {
                    dst[flst[i].pat] = static_cast<uint16_t>(dst[flst[i].pat] - (flst[i].pow3 << 1));
                }
            }
        }
        out_nf = nf;
#endif
    }

    inline void compute_current_eff(uint16_t eff[kNumPatterns]) const noexcept {
        const EvalFrame& cur = stack_[sp_];
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (cur.stm == 0u) {
            for (int k = 0; k < kNumNeonRegs; ++k) {
                vst1q_u16(eff + k * 8, vld1q_u16(cur.idx + k * 8));
            }
        } else {
            const uint16_t* mp = tables().max_idx_arr.data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                vst1q_u16(eff + off, vsubq_u16(vld1q_u16(mp + off), vld1q_u16(cur.idx + off)));
            }
        }
#else
        if (cur.stm == 0u) {
            std::memcpy(eff, cur.idx, sizeof(cur.idx));
        } else {
            const auto& mp = tables().max_idx_arr;
            for (int p = 0; p < kNumPatterns; ++p) {
                eff[p] = static_cast<uint16_t>(mp[p] - cur.idx[p]);
            }
        }
#endif
    }
