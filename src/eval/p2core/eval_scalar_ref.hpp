// Responsibility: Scalar reference kernels, compute_sigma_from_regs, build_tables, and member state.
// Included inside class P2CoreEvalBase; complete member functions and data members only.


    inline void compute_d1_eff(const PreInvertedState& st, int sq, uint64_t flipped,
                               uint16_t eff[kNumPatterns], uint8_t& out_nf) const noexcept {
        const auto& tbl = active_tables();
        uint8_t nf = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const uint16_t* dp_sq = tbl.delta_pow3[static_cast<size_t>(sq)].data();
        uint16x8_t v[kNumNeonRegs];
        for (int k = 0; k < kNumNeonRegs; ++k) {
            const int off = k * 8;
            v[k] = vaddq_u16(vld1q_u16(st.base + off), vld1q_u16(dp_sq + off));
        }
        uint64_t f = flipped;
        while (f) {
            const int fsq = __builtin_ctzll(f);
            f &= (f - 1ULL);
            ++nf;
            const uint16_t* dp = tbl.delta_pow3[static_cast<size_t>(fsq)].data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const uint16x8_t d = vld1q_u16(dp + k * 8);
                v[k] = vaddq_u16(v[k], vaddq_u16(d, d));
            }
        }
        for (int k = 0; k < kNumNeonRegs; ++k) vst1q_u16(eff + k * 8, v[k]);
#else
        std::memcpy(eff, st.base, sizeof(st.base));
        const uint8_t cnt = tbl.sq_count[static_cast<size_t>(sq)];
        const auto& lst   = tbl.sq_updates[static_cast<size_t>(sq)];
        for (uint8_t i = 0; i < cnt; ++i) {
            eff[lst[i].pat] = static_cast<uint16_t>(eff[lst[i].pat] + lst[i].pow3);
        }
        uint64_t f = flipped;
        while (f) {
            const int fsq = __builtin_ctzll(f);
            f &= (f - 1ULL);
            ++nf;
            const uint8_t fcnt = tbl.sq_count[static_cast<size_t>(fsq)];
            const auto& flst   = tbl.sq_updates[static_cast<size_t>(fsq)];
            for (uint8_t i = 0; i < fcnt; ++i) {
                eff[flst[i].pat] = static_cast<uint16_t>(eff[flst[i].pat] + (flst[i].pow3 << 1));
            }
        }
#endif
        out_nf = nf;
    }

    // L1-resident 8 -> 8 (SCReLU) -> 1 residual head (bit-exact NEON & scalar, v1/v2 only).
    template <typename TabT>
    static inline int32_t eval_nl_head(const TabT& tab, const int32_t g[kNumGroups]) noexcept {
        alignas(16) int16_t x[kNumGroups];
        for (int k = 0; k < kNumGroups; ++k) {
            x[k] = static_cast<int16_t>(std::clamp<int32_t>(asr32<7>(g[k] + 64), -255, 255));
        }
#if defined(__ARM_NEON) || defined(__aarch64__)
        const int16x8_t vx = vld1q_s16(x);
        int32_t nl_q3 = 0;
        for (int j = 0; j < kNlHidden; ++j) {
            const int16x8_t vw = vld1q_s16(tab.nl_w1[j]);
            int32x4_t prod = vmull_s16(vget_low_s16(vw), vget_low_s16(vx));
            prod           = vmlal_high_s16(prod, vw, vx);
            const int32_t z = tab.nl_b1[j] + vaddvq_s32(prod);
            const int32_t a = std::clamp<int32_t>(asr32<8>(z), 0, 127);
            const int32_t s = (a * a) >> 3;
            nl_q3 += static_cast<int32_t>(tab.nl_w2[j]) * s;
        }
        return asr32<4>(nl_q3 + 8);
#else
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
        return asr32<4>(nl_q3 + 8);
#endif
    }

    template <typename TabT>
    static inline int32_t v3_linear_q3_from_eff(const TabT& tab,
                                                const uint16_t eff[kNumPatterns],
                                                uint8_t disc_p) noexcept {
        const int8_t*  w8  = tab.w_i8;
        const int16_t* w16 = tab.w_i16;
        int32_t sum_i8_a = 0;
        int32_t sum_i8_b = 0;
        int32_t sum_i8_c = 0;
        int32_t sum_i16  = 0;
        if constexpr (PatternVer == 4) {
            for (int p = 0;  p < 4;  ++p) sum_i8_a += w8[kV3I8Off[0]  + eff[p]];
            for (int p = 4;  p < 8;  ++p) sum_i8_a += w8[kV3I8Off[1]  + eff[p]];
            for (int p = 8;  p < 16; ++p) sum_i8_a += w8[kV3I8Off[2]  + eff[p]];
            for (int p = 16; p < 20; ++p) sum_i8_b += w8[kV3I8Off[3]  + eff[p]];
            for (int p = 20; p < 24; ++p) sum_i8_c += w8[kV3I8Off[4]  + eff[p]];
            for (int p = 24; p < 28; ++p) sum_i16  += w16[kV3I16Off[5] + eff[p]];
            for (int p = 28; p < 32; ++p) sum_i16  += w16[kV3I16Off[6] + eff[p]];
            for (int p = 32; p < 34; ++p) sum_i16  += w16[kV3I16Off[7] + eff[p]];
            for (int p = 34; p < 36; ++p) sum_i16  += w16[kV3I16Off[8] + eff[p]];
            for (int p = 36; p < 40; ++p) sum_i16  += w16[kV3I16Off[9] + eff[p]];
        } else {
            if constexpr (CanonD4) {
                for (int p = 0;  p < 4;  ++p) sum_i8_a += w8[kV3CanonI8Off[0]  + canon_lr5(eff[p])];
                for (int p = 4;  p < 8;  ++p) sum_i8_a += w8[kV3CanonI8Off[1]  + canon_lr5(eff[p])];
                for (int p = 8;  p < 12; ++p) sum_i8_b += w8[kV3CanonI8Off[2]  + canon_f4lr3(eff[p])];
                for (int p = 12; p < 16; ++p) sum_i8_a += w8[kV3CanonI8Off[3]  + canon_f4lr3(eff[p])];
                for (int p = 16; p < 24; ++p) sum_i8_a += w8[kV3CanonI8Off[4]  + eff[p]];
                for (int p = 24; p < 28; ++p) sum_i8_b += w8[kV3CanonI8Off[5]  + canon_f2lr4(eff[p])];
                for (int p = 28; p < 32; ++p) sum_i8_c += w8[kV3CanonI8Off[6]  + canon_f4lr3(eff[p])];
                for (int p = 32; p < 36; ++p) sum_i8_c += w8[kV3CanonI8Off[7]  + canon_lr5(eff[p])];
                for (int p = 36; p < 40; ++p) sum_i8_c += w8[kV3CanonI8Off[8]  + canon_lr5(eff[p])];
                for (int p = 40; p < 44; ++p) sum_i8_c += w8[kV3CanonI8Off[9]  + canon_lr5(eff[p])];
                for (int p = 44; p < 46; ++p) sum_i8_c += w8[kV3CanonI8Off[10] + canon_lr5(eff[p])];
                for (int p = 46; p < 48; ++p) sum_i16  += w16[kV3I16Off[11] + eff[p]];
                for (int p = 48; p < 52; ++p) sum_i16  += w16[kV3I16Off[12] + eff[p]];
                for (int p = 52; p < 56; ++p) sum_i16  += w16[kV3I16Off[13] + eff[p]];
                for (int p = 56; p < 60; ++p) sum_i8_a += w8[kV3CanonI8Off[14] + canon_lr5(eff[p])];
                for (int p = 60; p < 64; ++p) sum_i8_c += w8[kV3CanonI8Off[15] + canon_lr5(eff[p])];
            } else {
                for (int p = 0;  p < 8;  ++p) sum_i8_a += w8[kV3I8Off[p < 4 ? 0 : 1] + eff[p]];
                for (int p = 8;  p < 12; ++p) sum_i8_b += w8[kV3I8Off[2]  + eff[p]];
                for (int p = 12; p < 16; ++p) sum_i8_a += w8[kV3I8Off[3]  + eff[p]];
                for (int p = 16; p < 24; ++p) sum_i8_a += w8[kV3I8Off[4]  + eff[p]];
                for (int p = 24; p < 28; ++p) sum_i8_b += w8[kV3I8Off[5]  + eff[p]];
                for (int p = 28; p < 32; ++p) sum_i8_c += w8[kV3I8Off[6]  + eff[p]];
                for (int p = 32; p < 36; ++p) sum_i8_c += w8[kV3I8Off[7]  + eff[p]];
                for (int p = 36; p < 40; ++p) sum_i8_c += w8[kV3I8Off[8]  + eff[p]];
                for (int p = 40; p < 44; ++p) sum_i8_c += w8[kV3I8Off[9]  + eff[p]];
                for (int p = 44; p < 46; ++p) sum_i8_c += w8[kV3I8Off[10] + eff[p]];
                for (int p = 46; p < 48; ++p) sum_i16  += w16[kV3I16Off[11] + eff[p]];
                for (int p = 48; p < 52; ++p) sum_i16  += w16[kV3I16Off[12] + eff[p]];
                for (int p = 52; p < 56; ++p) sum_i16  += w16[kV3I16Off[13] + eff[p]];
                for (int p = 56; p < 60; ++p) sum_i8_a += w8[kV3I8Off[14] + eff[p]];
                for (int p = 60; p < 64; ++p) sum_i8_c += w8[kV3I8Off[15] + eff[p]];
            }
        }
        return tab.linear_bias + sum_i16
             + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_a) << tab.stage_shift_a)
             + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_b) << tab.stage_shift_b)
             + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_c) << tab.stage_shift_c)
             + static_cast<int32_t>(tab.surplus[disc_p]);
    }

    inline int16_t eval_linear_from_eff(int ply, const uint16_t eff[kNumPatterns], uint8_t disc_p) const noexcept {
        const auto& tab = [&]() -> const auto& {
            if constexpr (CanonD4) return weights_->canon_stages[static_cast<size_t>(stage_idx(ply))];
            else return weights_->stages[static_cast<size_t>(stage_idx(ply))];
        }();
        if constexpr (PatternVer >= 3) {
            const int32_t total_q3 = v3_linear_q3_from_eff(tab, eff, disc_p);
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        } else {
            const int16_t*  wp = tab.w;
            const uint32_t* wo = tables().w_off.data();
            int32_t s0 = tab.linear_bias, s1 = 0, s2 = 0, s3 = 0;
            if constexpr (kHasSurplus) {
                s0 += static_cast<int32_t>(tab.surplus[disc_p]);
            } else {
                (void)disc_p;
            }
            for (int p = 0; p < kNumPatterns; p += 4) {
                s0 += static_cast<int32_t>(wp[wo[p + 0] + eff[p + 0]]);
                s1 += static_cast<int32_t>(wp[wo[p + 1] + eff[p + 1]]);
                s2 += static_cast<int32_t>(wp[wo[p + 2] + eff[p + 2]]);
                s3 += static_cast<int32_t>(wp[wo[p + 3] + eff[p + 3]]);
            }
            const int32_t sum = (s0 + s1) + (s2 + s3);
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(sum + 4), -SCORE_MAX, SCORE_MAX));
        }
    }

    inline int16_t eval_score_from_eff(int ply, const uint16_t eff[kNumPatterns],
                                       uint8_t disc_p, uint8_t disc_o,
                                       uint64_t P, uint64_t O,
                                       uint8_t pmask,
                                       uint64_t pre_my_moves = ~0ULL) const noexcept {
        const auto& tab = [&]() -> const auto& {
            if constexpr (CanonD4) return weights_->canon_stages[static_cast<size_t>(stage_idx(ply))];
            else return weights_->stages[static_cast<size_t>(stage_idx(ply))];
        }();
        if constexpr (PatternVer >= 3) {
            int32_t total_q3 = v3_linear_q3_from_eff(tab, eff, disc_p);
            uint8_t pot_idx = 32u, stab_idx = 16u;
#if defined(__ARM_NEON) || defined(__aarch64__)
            compute_pot_and_estab_idx_neon(P, O, pot_idx, stab_idx);
#else
            compute_pot_and_estab_idx_scalar(P, O, pot_idx, stab_idx);
#endif
            total_q3 += static_cast<int32_t>(tab.parity_lut[pmask])
                      + static_cast<int32_t>(tab.potmob_diff[pot_idx])
                      + static_cast<int32_t>(tab.edge_stab_diff[stab_idx]);
            if (use_nl_head_) {
                if (weights_->has_dual_screlu()) {
                    if (weights_->has_dual_screlu_p10()) {
                        const auto& ds = weights_->ds_p10_table[0];
                        uint8_t my_mob = 0u, opp_mob = 0u;
                        if (ds.use_exact_mob != 0u) {
                            const uint64_t my_mv = (pre_my_moves != ~0ULL) ? pre_my_moves : bb::get_moves(P, O);
                            my_mob  = mob_idx(my_mv);
                            opp_mob = mob_idx(bb::get_moves(O, P));
                        }
                        total_q3 += eval_ds32_p10_q3_from_eff(
                            ds, stage_idx(ply), eff, disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob);
                    } else {
                        auto run_ds = [&](const auto& ds) noexcept -> int32_t {
                            uint8_t my_mob = 0u, opp_mob = 0u;
                            if (ds.use_exact_mob != 0u) {
                                const uint64_t my_mv = (pre_my_moves != ~0ULL) ? pre_my_moves : bb::get_moves(P, O);
                                my_mob  = mob_idx(my_mv);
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
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        } else {
            (void)disc_o; (void)P; (void)O; (void)pmask; (void)pre_my_moves;
            const int16_t*  wp = tab.w;
            const uint32_t* wo = tables().w_off.data();

            if (!use_nl_head_ || !tab.nl_enabled) {
                if constexpr (kPrefetchDist > 0) {
                    for (int p = 0; p < kPrefetchDist * 4 && p < kNumPatterns; ++p) {
                        __builtin_prefetch(wp + wo[p] + eff[p], 0, kPrefetchLoc);
                    }
                }
                int32_t s0 = tab.linear_bias, s1 = 0, s2 = 0, s3 = 0;
                if constexpr (kHasSurplus) {
                    s0 += static_cast<int32_t>(tab.surplus[disc_p]);
                } else {
                    (void)disc_p;
                }
                for (int p = 0; p < kNumPatterns; p += 4) {
                    if constexpr (kPrefetchDist > 0) {
                        const int pf = p + kPrefetchDist * 4;
                        if (pf < kNumPatterns) {
                            __builtin_prefetch(wp + wo[pf + 0] + eff[pf + 0], 0, kPrefetchLoc);
                            __builtin_prefetch(wp + wo[pf + 1] + eff[pf + 1], 0, kPrefetchLoc);
                            __builtin_prefetch(wp + wo[pf + 2] + eff[pf + 2], 0, kPrefetchLoc);
                            __builtin_prefetch(wp + wo[pf + 3] + eff[pf + 3], 0, kPrefetchLoc);
                        }
                    }
                    s0 += static_cast<int32_t>(wp[wo[p + 0] + eff[p + 0]]);
                    s1 += static_cast<int32_t>(wp[wo[p + 1] + eff[p + 1]]);
                    s2 += static_cast<int32_t>(wp[wo[p + 2] + eff[p + 2]]);
                    s3 += static_cast<int32_t>(wp[wo[p + 3] + eff[p + 3]]);
                }
                const int32_t total_q3 = (s0 + s1) + (s2 + s3);
                return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
            }

            if constexpr (kPrefetchDist > 0) {
                for (int grp = 0; grp < kPrefetchDist && grp < kNumGroups; ++grp) {
                    const int pb = grp * kGroupSize;
                    for (int k = 0; k < kGroupSize; ++k) {
                        __builtin_prefetch(wp + wo[pb + k] + eff[pb + k], 0, kPrefetchLoc);
                    }
                }
            }

            int32_t g[kNumGroups];
            int32_t lin_q3 = tab.linear_bias;
            if constexpr (kHasSurplus) {
                lin_q3 += static_cast<int32_t>(tab.surplus[disc_p]);
            } else {
                (void)disc_p;
            }
            for (int grp = 0; grp < kNumGroups; ++grp) {
                if constexpr (kPrefetchDist > 0) {
                    const int pf_grp = grp + kPrefetchDist;
                    if (pf_grp < kNumGroups) {
                        const int pb = pf_grp * kGroupSize;
                        for (int k = 0; k < kGroupSize; ++k) {
                            __builtin_prefetch(wp + wo[pb + k] + eff[pb + k], 0, kPrefetchLoc);
                        }
                    }
                }
                const int base = grp * kGroupSize;
                const int32_t gs =
                    (static_cast<int32_t>(wp[wo[base + 0] + eff[base + 0]]) +
                     static_cast<int32_t>(wp[wo[base + 1] + eff[base + 1]])) +
                    (static_cast<int32_t>(wp[wo[base + 2] + eff[base + 2]]) +
                     static_cast<int32_t>(wp[wo[base + 3] + eff[base + 3]])) +
                    (static_cast<int32_t>(wp[wo[base + 4] + eff[base + 4]]) +
                     static_cast<int32_t>(wp[wo[base + 5] + eff[base + 5]])) +
                    (static_cast<int32_t>(wp[wo[base + 6] + eff[base + 6]]) +
                     static_cast<int32_t>(wp[wo[base + 7] + eff[base + 7]]));
                g[grp] = gs;
                lin_q3 += gs;
            }

            const int32_t total_q3 = lin_q3 + eval_nl_head(tab, g);
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        }
    }

    // Phase E34-A: Lazy-NL FastGate (Scalar) — bit-exact with eval_score_from_regs_lazy
    inline int16_t eval_score_from_eff_lazy(int ply, const uint16_t eff[kNumPatterns],
                                            uint8_t disc_p, uint8_t disc_o,
                                            uint64_t P, uint64_t O,
                                            uint8_t pmask,
                                            int alpha, int beta, int fg_margin,
                                            bool& out_lazy_hit,
                                            uint64_t pre_my_moves = ~0ULL) const noexcept {
        if constexpr (PatternVer >= 3) {
            const bool use_ds   = use_nl_head_ && weights_->has_dual_screlu();
            const bool use_fm8  = use_nl_head_ && !use_ds && weights_->has_folded_fm8();
            const bool use_fm16 = use_nl_head_ && !use_ds && !use_fm8 && weights_->has_folded_fm16();
            if (use_ds || use_fm8 || use_fm16) {
                const int st_id = stage_idx(ply);
                const auto& tab = [&]() -> const auto& {
                    if constexpr (CanonD4) return weights_->canon_stages[static_cast<size_t>(st_id)];
                    else return weights_->stages[static_cast<size_t>(st_id)];
                }();
                int32_t total_q3 = v3_linear_q3_from_eff(tab, eff, disc_p);
                const int32_t safe_margin = std::max(0, fg_margin);
                const int32_t pat_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                const int32_t glob_pad = stage_max_glob_units_[static_cast<size_t>(st_id)];
                if (pat_sc >= beta + safe_margin + glob_pad || pat_sc <= alpha - safe_margin - glob_pad) {
                    out_lazy_hit = true;
                    return static_cast<int16_t>(pat_sc);
                }
                uint8_t pot_idx = 32u, stab_idx = 16u;
#if defined(__ARM_NEON) || defined(__aarch64__)
                compute_pot_and_estab_idx_neon(P, O, pot_idx, stab_idx);
#else
                compute_pot_and_estab_idx_scalar(P, O, pot_idx, stab_idx);
#endif
                total_q3 += static_cast<int32_t>(tab.parity_lut[pmask])
                          + static_cast<int32_t>(tab.potmob_diff[pot_idx])
                          + static_cast<int32_t>(tab.edge_stab_diff[stab_idx]);
                const int32_t lin_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                if (lin_sc >= beta + safe_margin || lin_sc <= alpha - safe_margin) {
                    out_lazy_hit = true;
                    return static_cast<int16_t>(lin_sc);
                }
                out_lazy_hit = false;
                if (use_ds) {
                    if (weights_->has_dual_screlu_p10()) {
                        const auto& ds = weights_->ds_p10_table[0];
                        uint8_t my_mob = 0u, opp_mob = 0u;
                        if (ds.use_exact_mob != 0u) {
                            const uint64_t my_mv = (pre_my_moves != ~0ULL) ? pre_my_moves : bb::get_moves(P, O);
                            my_mob  = mob_idx(my_mv);
                            opp_mob = mob_idx(bb::get_moves(O, P));
                        }
                        total_q3 += eval_ds32_p10_q3_from_eff(
                            ds, st_id, eff, disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob);
                    } else {
                        auto run_ds = [&](const auto& ds) noexcept -> int32_t {
                            uint8_t my_mob = 0u, opp_mob = 0u;
                            if (ds.use_exact_mob != 0u) {
                                const uint64_t my_mv = (pre_my_moves != ~0ULL) ? pre_my_moves : bb::get_moves(P, O);
                                my_mob  = mob_idx(my_mv);
                                opp_mob = mob_idx(bb::get_moves(O, P));
                            }
                            return eval_dual_screlu_q3_from_eff(
                                ds, st_id, eff, disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob,
                                weights_->ds_pat_ext_ptr(), weights_->ds_l2_ptr());
                        };
                        total_q3 += weights_->has_dual_screlu32()
                            ? run_ds(weights_->ds_table32[0])
                            : run_ds(weights_->ds_table[0]);
                    }
                } else if (use_fm8) {
                    total_q3 += eval_folded_fm_q3_from_eff(
                        weights_->fm_table[0], st_id, eff, disc_p, pmask, pot_idx, stab_idx,
                        weights_->fm_v2_ptr8());
                } else {
                    total_q3 += eval_folded_fm_q3_from_eff(
                        weights_->fm_table[0], st_id, eff, disc_p, pmask, pot_idx, stab_idx,
                        weights_->fm_v2_ptr16());
                }
                return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
            }
        }
        (void)alpha; (void)beta; (void)fg_margin;
        out_lazy_hit = false;
        return eval_score_from_eff(ply, eff, disc_p, disc_o, P, O, pmask, pre_my_moves);
    }

    inline EvalOutput eval_full_with_sigma(int ply, const uint16_t eff[kNumPatterns],
                                           uint8_t disc_p, uint8_t disc_o,
                                           uint64_t P, uint64_t O,
                                           uint8_t pmask,
                                           uint64_t pre_my_moves = ~0ULL) const noexcept {
        const int16_t sc = eval_score_from_eff(ply, eff, disc_p, disc_o, P, O, pmask, pre_my_moves);
        uint16_t sig = 0u;
        if (use_sigma_) {
            const uint8_t*  vp  = weights_->var_ptr(stage_idx(ply));
            const auto&     tbl = tables();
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

#if defined(__ARM_NEON) || defined(__aarch64__)
    inline uint16_t compute_sigma_from_regs(int ply, const uint16x8_t v[kNumNeonRegs]) const noexcept {
        const uint8_t* vp = active_var_ptr(stage_idx(ply));
        uint32_t var_sum = 0u;
        if constexpr (PatternVer == 4) {
            const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
            const uint64_t q3_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[3]), 0);
            const uint64_t q3_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[3]), 1);
            const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
            const uint64_t q4_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 1);
            var_sum = sum4_same_type_u8(vp + 0u,     q0_lo)
                    + sum4_same_type_u8(vp + 59049u, q3_lo)
                    + sum4_same_type_u8(vp + 65610u, q3_hi)
                    + static_cast<uint32_t>(vp[72171u + static_cast<uint16_t>(q4_lo >> 32)])
                    + static_cast<uint32_t>(vp[72171u + static_cast<uint16_t>(q4_lo >> 48)])
                    + sum4_same_type_u8(vp + 78732u, q4_hi);
        } else {
            const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
            const uint64_t q0_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 1);
            const uint64_t q3_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[3]), 1);
            const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
            const uint64_t q4_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 1);
            const uint64_t q5_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[5]), 0);
            const uint64_t q5_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[5]), 1);
            if constexpr (PatternVer == 3) {
                (void)q3_hi; (void)q4_lo; (void)q4_hi; (void)q5_lo;
                const uint64_t q6_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[6]), 0);
                const uint64_t q6_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[6]), 1);
                var_sum = sum4_same_type_u8(vp + 0u,      q0_lo)
                        + sum4_same_type_u8(vp + 59049u,  q0_hi)
                        + static_cast<uint32_t>(vp[118098u + static_cast<uint16_t>(q5_hi >> 32)])
                        + static_cast<uint32_t>(vp[118098u + static_cast<uint16_t>(q5_hi >> 48)])
                        + sum4_same_type_u8(vp + 124659u, q6_lo)
                        + sum4_same_type_u8(vp + 144342u, q6_hi);
            } else if constexpr (PatternVer == 2) {
                var_sum = sum4_same_type_u8(vp + 0u,      q0_lo)
                        + sum4_same_type_u8(vp + 59049u,  q0_hi)
                        + sum4_same_type_u8(vp + 118098u, q3_hi)
                        + sum4_same_type_u8(vp + 137781u, q4_lo)
                        + sum4_same_type_u8(vp + 144342u, q4_hi)
                        + sum4_same_type_u8(vp + 150903u, q5_lo)
                        + static_cast<uint32_t>(vp[157464u + static_cast<uint16_t>(q5_hi)])
                        + static_cast<uint32_t>(vp[157464u + static_cast<uint16_t>(q5_hi >> 16)]);
            } else {
                const uint64_t q1_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[1]), 0);
                var_sum = sum4_same_type_u8(vp + 0u,      q0_lo)
                        + sum4_same_type_u8(vp + 59049u,  q0_hi)
                        + sum4_same_type_u8(vp + 118098u, q1_lo)
                        + sum4_same_type_u8(vp + 137781u, q3_hi)
                        + sum4_same_type_u8(vp + 157464u, q4_lo)
                        + sum4_same_type_u8(vp + 164025u, q4_hi)
                        + sum4_same_type_u8(vp + 170586u, q5_lo)
                        + static_cast<uint32_t>(vp[177147u + static_cast<uint16_t>(q5_hi)])
                        + static_cast<uint32_t>(vp[177147u + static_cast<uint16_t>(q5_hi >> 16)]);
            }
        }
        if (var_sum == 0u) return 0u;
        const uint32_t lut_i = std::clamp<uint32_t>((var_sum + 4u) >> 3, 1u, 255u);
        return p2core_sqrt_lut()[lut_i];
    }

    inline EvalOutput eval_full_with_sigma_from_regs(int ply, const uint16x8_t v[kNumNeonRegs],
                                                     uint8_t disc_p, uint8_t disc_o,
                                                     uint64_t P, uint64_t O,
                                                     uint8_t pmask,
                                                     uint64_t pre_my_moves = ~0ULL) const noexcept {
        const int16_t sc  = eval_score_from_regs(ply, v, disc_p, disc_o, P, O, pmask, pre_my_moves);
        const uint16_t sig = use_sigma_ ? compute_sigma_from_regs(ply, v) : 0u;
        return EvalOutput{sc, sig};
    }
#endif

    static PatternTables build_tables() noexcept {
        struct BaseDef {
            uint8_t num_cells;
            uint8_t group_id;
            uint8_t has_var;
            uint8_t cells[10];
        };
        auto c = [](int r, int col) constexpr -> uint8_t {
            return static_cast<uint8_t>(r * 8 + col);
        };

        // Pattern types ordered strictly by spatial group (v1..v3: 8x8=64, v4: 5x8=40):
        const std::array<BaseDef, kNumTypes> bases = [&]() constexpr -> std::array<BaseDef, kNumTypes> {
            if constexpr (PatternVer == 4) {
                return std::array<BaseDef, kNumTypes>{{
                    // G0 (8): Edge+2X (4, var) + Corner3x3+Diag (4)
                    {10, 0, 1, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,1),c(1,6)}},
                    {10, 0, 0, {c(0,0),c(0,1),c(0,2),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(2,2),c(3,3)}},
                    // G1 (8): Corner2x5 (8)
                    {10, 1, 0, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(1,0),c(1,1),c(1,2),c(1,3),c(1,4)}},
                    // G2 (8): Corner10_tri (4) + Line2+2C (4)
                    {10, 2, 0, {c(0,0),c(0,1),c(0,2),c(0,3),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(3,0)}},
                    {10, 2, 0, {c(1,0),c(1,1),c(1,2),c(1,3),c(1,4),c(1,5),c(1,6),c(1,7),c(0,1),c(0,6)}},
                    // G3 (8): Line3 (4, var, i16) + Line4 (4, var, i16)
                    { 8, 3, 1, {c(2,0),c(2,1),c(2,2),c(2,3),c(2,4),c(2,5),c(2,6),c(2,7),0,0}},
                    { 8, 3, 1, {c(3,0),c(3,1),c(3,2),c(3,3),c(3,4),c(3,5),c(3,6),c(3,7),0,0}},
                    // G4 (8): Diag8 (2, i16) + Center2x4 (2, var, i16) + Diag7+2Cnr (4, var, i16)
                    { 8, 4, 0, {c(0,0),c(1,1),c(2,2),c(3,3),c(4,4),c(5,5),c(6,6),c(7,7),0,0}},
                    { 8, 4, 1, {c(2,3),c(2,4),c(3,3),c(3,4),c(4,3),c(4,4),c(5,3),c(5,4),0,0}},
                    { 9, 4, 1, {c(0,1),c(1,2),c(2,3),c(3,4),c(4,5),c(5,6),c(6,7),c(0,0),c(7,7),0}}
                }};
            } else if constexpr (PatternVer == 3) {
                return std::array<BaseDef, kNumTypes>{{
                // G0 (8): Edge+2X (4, var) + Edge+2C (4, var)
                {10, 0, 1, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,1),c(1,6)}},
                {10, 0, 1, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,2),c(1,5)}},
                // G1 (8): CornerCross10 (4) + Corner3x3+Diag (4)
                {10, 1, 0, {c(0,0),c(1,1),c(2,2),c(3,3),c(0,1),c(1,0),c(1,2),c(2,1),c(2,3),c(3,2)}},
                {10, 1, 0, {c(0,0),c(0,1),c(0,2),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(2,2),c(3,3)}},
                // G2 (8): Corner2x5 (8)
                {10, 2, 0, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(1,0),c(1,1),c(1,2),c(1,3),c(1,4)}},
                // G3 (8): Corner10_tri (4) + Inner3x3+Corner (4)
                {10, 3, 0, {c(0,0),c(0,1),c(0,2),c(0,3),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(3,0)}},
                {10, 3, 0, {c(0,0),c(1,1),c(1,2),c(1,3),c(2,1),c(2,2),c(2,3),c(3,1),c(3,2),c(3,3)}},
                // G4 (8): Line2+2C (4) + Line3+2B (4)
                {10, 4, 0, {c(1,0),c(1,1),c(1,2),c(1,3),c(1,4),c(1,5),c(1,6),c(1,7),c(0,1),c(0,6)}},
                {10, 4, 0, {c(2,0),c(2,1),c(2,2),c(2,3),c(2,4),c(2,5),c(2,6),c(2,7),c(1,0),c(1,7)}},
                // G5 (8): Line4+2B (4) + Diag8+Center2 (2) + Center2x4 (2, var, i16)
                {10, 5, 0, {c(3,0),c(3,1),c(3,2),c(3,3),c(3,4),c(3,5),c(3,6),c(3,7),c(2,0),c(2,7)}},
                {10, 5, 0, {c(0,0),c(1,1),c(2,2),c(3,3),c(4,4),c(5,5),c(6,6),c(7,7),c(3,4),c(4,3)}},
                { 8, 5, 1, {c(2,3),c(2,4),c(3,3),c(3,4),c(4,3),c(4,4),c(5,3),c(5,4),0,0}},
                // G6 (8): Diag7+2Corner (4, var, i16) + Diag6+2C (4, var, i16)
                { 9, 6, 1, {c(0,1),c(1,2),c(2,3),c(3,4),c(4,5),c(5,6),c(6,7),c(0,0),c(7,7),0}},
                { 8, 6, 1, {c(0,2),c(1,3),c(2,4),c(3,5),c(4,6),c(5,7),c(0,1),c(6,7),0,0}},
                // G7 (8): Edge+2M (4) + MidWedge10 (4)
                {10, 7, 0, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,3),c(1,4)}},
                {10, 7, 0, {c(1,2),c(1,3),c(1,4),c(1,5),c(2,1),c(2,2),c(2,3),c(2,4),c(2,5),c(2,6)}}
                }};
            } else {
                return std::array<BaseDef, kNumTypes>{{
                // Group 0 (8 inst): Edge+2X (4) + Edge+2C (4)
                {10, 0, 1, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,1),c(1,6)}},
                {10, 0, 1, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,2),c(1,5)}},
                // Group 1 (8 inst): v1=Corner3x3(4) / v2=CornerCross10(4) + Corner3x3+Diag(4)
                (PatternVer == 1
                    ? BaseDef{ 9, 1, 1, {c(0,0),c(0,1),c(0,2),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(2,2),0}}
                    : BaseDef{10, 1, 0, {c(0,0),c(1,1),c(2,2),c(3,3),c(0,1),c(1,0),c(1,2),c(2,1),c(2,3),c(3,2)}}),
                {10, 1, 0, {c(0,0),c(0,1),c(0,2),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(2,2),c(3,3)}},
                // Group 2 (8 inst): Corner2x5 (8)
                {10, 2, 0, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(1,0),c(1,1),c(1,2),c(1,3),c(1,4)}},
                // Group 3 (8 inst): Corner10_tri (4) + Inner3x3 (4)
                {10, 3, 0, {c(0,0),c(0,1),c(0,2),c(0,3),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(3,0)}},
                { 9, 3, 1, {c(1,1),c(1,2),c(1,3),c(2,1),c(2,2),c(2,3),c(3,1),c(3,2),c(3,3),0}},
                // Group 4 (8 inst): Line2 (4) + Line3 (4)
                { 8, 4, 1, {c(1,0),c(1,1),c(1,2),c(1,3),c(1,4),c(1,5),c(1,6),c(1,7),0,0}},
                { 8, 4, 1, {c(2,0),c(2,1),c(2,2),c(2,3),c(2,4),c(2,5),c(2,6),c(2,7),0,0}},
                // Group 5 (8 inst): Line4 (4) + Diag8 (2) + Center2x4 (2)
                { 8, 5, 1, {c(3,0),c(3,1),c(3,2),c(3,3),c(3,4),c(3,5),c(3,6),c(3,7),0,0}},
                { 8, 5, 1, {c(0,0),c(1,1),c(2,2),c(3,3),c(4,4),c(5,5),c(6,6),c(7,7),0,0}},
                { 8, 5, 0, {c(2,3),c(2,4),c(3,3),c(3,4),c(4,3),c(4,4),c(5,3),c(5,4),0,0}},
                // Group 6 (8 inst): Diag7 (4) + Diag6 (4)
                { 7, 6, 0, {c(0,1),c(1,2),c(2,3),c(3,4),c(4,5),c(5,6),c(6,7),0,0,0}},
                { 6, 6, 0, {c(0,2),c(1,3),c(2,4),c(3,5),c(4,6),c(5,7),0,0,0,0}},
                // Group 7 (8 inst): Diag5 (4) + v1=Diag4(4) / v2=MidWedge10(4)
                { 5, 7, 0, {c(0,3),c(1,4),c(2,5),c(3,6),c(4,7),0,0,0,0,0}},
                (PatternVer == 1
                    ? BaseDef{ 4, 7, 0, {c(0,4),c(1,5),c(2,6),c(3,7),0,0,0,0,0,0}}
                    : BaseDef{10, 7, 0, {c(1,2),c(1,3),c(1,4),c(1,5),c(2,1),c(2,2),c(2,3),c(2,4),c(2,5),c(2,6)}})
                }};
            }
        }();

        uint32_t pow3_arr[11];
        pow3_arr[0] = 1;
        for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;

        PatternTables tbl{};
        int pat_idx    = 0;
        int var_idx    = 0;
        uint32_t w_cur = 0;
        uint32_t v_cur = 0;

        for (int tid = 0; tid < kNumTypes; ++tid) {
            const auto& bd    = bases[static_cast<size_t>(tid)];
            const int k       = bd.num_cells;
            const uint32_t sc = pow3_arr[k];

            auto& tinfo = tbl.types[static_cast<size_t>(tid)];
            tinfo.num_cells   = bd.num_cells;
            tinfo.group_id    = bd.group_id;
            tinfo.has_var     = bd.has_var;
            tinfo.state_count = sc;
            tinfo.w_offset    = w_cur;
            tinfo.var_offset  = bd.has_var ? v_cur : 0u;
            if (w_cur != kTypeOff[tid]) std::abort();

            uint64_t base_mask = 0ULL;
            for (int i = 0; i < k; ++i) base_mask |= (1ULL << bd.cells[i]);

            std::vector<uint64_t> seen_masks;
            for (int sym = 0; sym < 8; ++sym) {
                uint64_t m = 0ULL;
                uint8_t transformed[10]{};
                for (int i = 0; i < k; ++i) {
                    transformed[i] = static_cast<uint8_t>(d4_sq(bd.cells[i], sym));
                    m |= (1ULL << transformed[i]);
                }
                if (m == base_mask) {
                    const uint8_t si = tinfo.num_stab++;
                    for (int i = 0; i < k; ++i) {
                        for (int j = 0; j < k; ++j) {
                            if (transformed[i] == bd.cells[j]) {
                                tinfo.stab_perms[si][i] = static_cast<uint8_t>(j);
                                break;
                            }
                        }
                    }
                }
                bool dup = false;
                for (uint64_t sm : seen_masks) {
                    if (sm == m) { dup = true; break; }
                }
                if (!dup) {
                    seen_masks.push_back(m);
                    auto& ps       = tbl.pats[static_cast<size_t>(pat_idx)];
                    ps.type_id     = static_cast<uint8_t>(tid);
                    ps.group_id    = bd.group_id;
                    ps.num_cells   = bd.num_cells;
                    ps.has_var     = bd.has_var;
                    ps.state_count = sc;
                    uint16_t cell_w[10]{};
                    uint32_t pat_max_idx   = sc - 1u;
                    uint32_t pat_empty_idx = (sc - 1u) / 2u;
                    for (int i = 0; i < k; ++i) cell_w[i] = static_cast<uint16_t>(pow3_arr[i]);
                    if constexpr (CanonD4) {
                        auto assign_lr5 = [&](const int Lp[5], const int Rp[5]) {
                            static constexpr uint16_t kLw[5] = {1u, 3u, 9u, 27u, 81u};
                            static constexpr uint16_t kRw[5] = {256u, 768u, 2304u, 6912u, 20736u};
                            for (int j = 0; j < 5; ++j) {
                                cell_w[Lp[j]] = kLw[j];
                                cell_w[Rp[j]] = kRw[j];
                            }
                            pat_max_idx   = 0xF2F2u;
                            pat_empty_idx = 0x7979u;
                        };
                        auto assign_f4lr3 = [&](const int Fp[4], const int Lp[3], const int Rp[3]) {
                            static constexpr uint16_t kFw[4] = {1u, 3u, 9u, 27u};
                            static constexpr uint16_t kLw[3] = {81u, 243u, 729u};
                            static constexpr uint16_t kRw[3] = {2187u, 6561u, 19683u};
                            for (int j = 0; j < 4; ++j) cell_w[Fp[j]] = kFw[j];
                            for (int j = 0; j < 3; ++j) {
                                cell_w[Lp[j]] = kLw[j];
                                cell_w[Rp[j]] = kRw[j];
                            }
                            pat_max_idx   = 59048u;
                            pat_empty_idx = 29524u;
                        };
                        if (tid == 0 || tid == 1 || tid == 7 || tid == 8 || tid == 9 || tid == 10 || tid == 14) {
                            static constexpr int kLp[5] = {0, 1, 2, 3, 8};
                            static constexpr int kRp[5] = {7, 6, 5, 4, 9};
                            assign_lr5(kLp, kRp);
                        } else if (tid == 15) {
                            static constexpr int kLp[5] = {0, 1, 4, 5, 6};
                            static constexpr int kRp[5] = {3, 2, 9, 8, 7};
                            assign_lr5(kLp, kRp);
                        } else if (tid == 2) {
                            static constexpr int kFp[4] = {0, 1, 2, 3};
                            static constexpr int kLp[3] = {4, 6, 8};
                            static constexpr int kRp[3] = {5, 7, 9};
                            assign_f4lr3(kFp, kLp, kRp);
                        } else if (tid == 3) {
                            static constexpr int kFp[4] = {0, 4, 8, 9};
                            static constexpr int kLp[3] = {1, 2, 5};
                            static constexpr int kRp[3] = {3, 6, 7};
                            assign_f4lr3(kFp, kLp, kRp);
                        } else if (tid == 6) {
                            static constexpr int kFp[4] = {0, 1, 5, 9};
                            static constexpr int kLp[3] = {2, 3, 6};
                            static constexpr int kRp[3] = {4, 7, 8};
                            assign_f4lr3(kFp, kLp, kRp);
                        } else if (tid == 5) {
                            static constexpr int kFp[2] = {0, 5};
                            static constexpr int kLp[4] = {1, 2, 3, 6};
                            static constexpr int kRp[4] = {4, 7, 9, 8};
                            static constexpr uint16_t kFw[2] = {1u, 3u};
                            static constexpr uint16_t kLw[4] = {9u, 27u, 81u, 243u};
                            static constexpr uint16_t kRw[4] = {729u, 2187u, 6561u, 19683u};
                            for (int j = 0; j < 2; ++j) cell_w[kFp[j]] = kFw[j];
                            for (int j = 0; j < 4; ++j) {
                                cell_w[kLp[j]] = kLw[j];
                                cell_w[kRp[j]] = kRw[j];
                            }
                            pat_max_idx   = 59048u;
                            pat_empty_idx = 29524u;
                        }
                    }
                    ps.max_idx     = pat_max_idx;
                    ps.empty_idx   = pat_empty_idx;
                    ps.w_offset    = w_cur;
                    ps.var_offset  = bd.has_var ? v_cur : 0u;
                    tbl.max_idx_arr[static_cast<size_t>(pat_idx)] = static_cast<uint16_t>(pat_max_idx);
                    tbl.w_off[static_cast<size_t>(pat_idx)]       = w_cur;
                    if (bd.has_var) {
                        tbl.var_pat_idx[static_cast<size_t>(var_idx)] = static_cast<uint8_t>(pat_idx);
                        tbl.var_off[static_cast<size_t>(var_idx)]     = v_cur;
                        ++var_idx;
                    }
                    for (int i = 0; i < k; ++i) {
                        ps.cells[i] = transformed[i];
                        const uint8_t sq   = transformed[i];
                        const uint8_t cidx = tbl.sq_count[sq]++;
                        if (cidx >= kMaxSqPats) std::abort();
                        tbl.sq_updates[sq][cidx] = SqPatUpdate{
                            cell_w[i],
                            static_cast<uint8_t>(pat_idx)
                        };
                        tbl.delta_pow3[sq][static_cast<size_t>(pat_idx)] = cell_w[i];
                        tbl.delta_pow3_x2[sq][static_cast<size_t>(pat_idx)] = static_cast<uint16_t>(cell_w[i] << 1);
                    }
                    ++pat_idx;
                }
            }

            w_cur += sc;
            if (bd.has_var) v_cur += sc;
        }

        if (pat_idx != kNumPatterns || var_idx != kVarInsts ||
            w_cur != static_cast<uint32_t>(kTotalStates) ||
            v_cur != static_cast<uint32_t>(kVarStates)) {
            std::abort();
        }
        return tbl;
    }

    inline static const PatternTables kTables = build_tables();

    static constexpr int kMaxStackDepth = 96; // 60 plies + generous pass margin
    struct alignas(64) EvalFrame {
        alignas(16) uint16_t idx[kNumPatterns]{};
        uint8_t  stm    = 0u;
        uint8_t  p_cnt  = 0u;
        uint8_t  o_cnt  = 0u;
        uint8_t  parity = 0u;
        uint64_t cur_P  = 0ULL;
        uint64_t cur_O  = 0ULL;
    };
    static_assert(sizeof(EvalFrame) == ((PatternVer == 4) ? 128 : 192),
                  "EvalFrame must be 128 bytes (v4) or 192 bytes (v1..v3)");

    std::shared_ptr<const Weights> weights_;
    std::shared_ptr<const RuntimeV3Data> rt_v3_;
    const PatternTables* active_tbl_ptr_ = &kTables;
    const StageTable* active_stages_ptr_ = nullptr;
    const VarStageTable* active_var_stages_ptr_ = nullptr;
    const DualScreluTable32* ds32_pure_ptr_ = nullptr;
    const DualScreluL2Table* ds32_l2_ptr_ = nullptr;
    const DualScreluP10Table* ds32_p10_ptr_ = nullptr;
    const P10CanonLuts* p10_luts_ptr_ = nullptr;
    uint64_t ds32_stage_mask_ = 0ULL;
    bool ds32_has_lin_mob_ = false;
    int  num_stages_  = kDefaultStages;
    bool use_nl_head_ = true;
    bool use_sigma_   = true;
    EvalFrame stack_[kMaxStackDepth]{};
    int sp_ = 0;
    int overflow_depth_ = 0;
    std::array<int32_t, kMaxStages> stage_max_glob_units_{};
    std::array<StageMetaV3, kMaxStages> stage_meta_v3_{};
