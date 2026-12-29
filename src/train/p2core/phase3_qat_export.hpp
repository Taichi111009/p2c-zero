                                        apply_ste_update(qs.potmob[static_cast<size_t>(i)], qs.potmob_init[static_cast<size_t>(i)],
                                                         qs.potmob_fq[static_cast<size_t>(i)], qs.potmob_m[static_cast<size_t>(i)],
                                                         qs.potmob_v[static_cast<size_t>(i)], qs.potmob_step[static_cast<size_t>(i)],
                                                         g_avg, 1024.0f, 31.5f,
                                                         use_qat_ema ? &qs.potmob_ema[static_cast<size_t>(i)] : nullptr, ema_beta_small);
                                    }
                                    for (int i = 0; i < kEdgeStabStates; ++i) {
                                        if ((est_c[i] | est_pc[i]) == 0u) continue;
                                        const float g_avg = ((est_c[i] > 0u) ? (est_g[i] / static_cast<float>(est_c[i])) : 0.0f)
                                                          + ((est_pc[i] > 0u) ? (est_pg[i] / static_cast<float>(est_pc[i])) : 0.0f);
                                        apply_ste_update(qs.estab[static_cast<size_t>(i)], qs.estab_init[static_cast<size_t>(i)],
                                                         qs.estab_fq[static_cast<size_t>(i)], qs.estab_m[static_cast<size_t>(i)],
                                                         qs.estab_v[static_cast<size_t>(i)], qs.estab_step[static_cast<size_t>(i)],
                                                         g_avg, 1024.0f, 31.5f,
                                                         use_qat_ema ? &qs.estab_ema[static_cast<size_t>(i)] : nullptr, ema_beta_small);
                                    }
                                    if ((bias_c | bias_pc) > 0u) {
                                        float g_avg = ((bias_c > 0u) ? (bias_g / static_cast<float>(bias_c)) : 0.0f)
                                                    + ((bias_pc > 0u) ? (bias_pg / static_cast<float>(bias_pc)) : 0.0f);
                                        if (cfg.qat_anchor_reg > 0.0f) {
                                            g_avg += cfg.qat_anchor_reg * (qs.bias - qs.bias_init);
                                        }
                                        adamw_update(qs.bias, qs.bias_m, qs.bias_v, qs.bias_step, g_avg, lr, 0.0f, 64.0f);
                                        qs.bias_fq = std::round(qs.bias * 1024.0f) / 1024.0f;
                                        if (use_qat_ema) {
                                            qs.bias_ema = ema_beta_small * qs.bias_ema + (1.0f - ema_beta_small) * qs.bias;
                                        }
                                    }
                                }
                            });

                            if (n_pr > 0u) {
                                q_pair_cursor = (q_pair_cursor + n_pr) % q_psz;
                            }
                        }
                    }

                    // Unfold D4-canonical QAT weights back into stages[st]
                    trainer_pool->run([&](int tid) {
                        for (int st = tid; st < n_stages; st += n_threads) {
                            const auto& qs = qst[static_cast<size_t>(st)];
                            auto& dst = stages[static_cast<size_t>(st)];
                            const auto& w_src   = use_qat_ema ? qs.w_ema       : qs.w_canon;
                            const auto& par_src = use_qat_ema ? qs.parity_ema  : qs.parity;
                            for (int i = 0; i < kTotalStates; ++i) {
                                dst.w[static_cast<size_t>(i)] = w_src[hmap.raw_to_canon[static_cast<size_t>(i)]];
                            }
                            dst.surplus = use_qat_ema ? qs.surplus_ema : qs.surplus;
                            for (int m = 0; m < kParityStates; ++m) {
                                dst.parity[static_cast<size_t>(m)] = par_src[static_cast<size_t>(kParityCanon[static_cast<size_t>(m)])];
                            }
                            dst.potmob = use_qat_ema ? qs.potmob_ema : qs.potmob;
                            dst.estab  = use_qat_ema ? qs.estab_ema  : qs.estab;
                            dst.bias   = use_qat_ema ? qs.bias_ema   : qs.bias;
                        }
                    });
                    // Refresh per-stage linear MAE baseline for Phase 2a gating
                    if (!has_built_nl) {
                        rep.phase1_val = evaluate_val(false, &p1_st_mae);
                    }
                }
            }
        }

        // ---------------------------------------------------------------------
        // Pre-allocate quantized weights and stage-bucketed validation index;
        // for P2CoreV3 (kPatternVer == 3), finalize linear quantization,
        // symmetrization, and int8 bias correction BEFORE Phase 2a QB & Phase 2b var.
        // ---------------------------------------------------------------------
        auto qw = std::make_shared<typename EvalT::Weights>(n_stages);
        std::vector<std::vector<uint32_t>> val_by_stage(static_cast<size_t>(n_stages));
        for (size_t k = 0; k < val_cache.size(); ++k) {
            val_by_stage[static_cast<size_t>(val_cache[k].stage)].push_back(static_cast<uint32_t>(k));
        }

        auto evaluate_quant_val_v3 = [&](bool use_qb, std::vector<double>* per_stage_mae = nullptr) -> P2CoreValReport {
            P2CoreValReport vr{};
            if (val_cache.empty()) return vr;
            std::vector<double> st_abs(static_cast<size_t>(n_stages), 0.0);
            std::vector<double> st_sq(static_cast<size_t>(n_stages), 0.0);
            std::vector<double> st_mid_abs(static_cast<size_t>(n_stages), 0.0);
            std::vector<uint64_t> st_mid_n(static_cast<size_t>(n_stages), 0u);
            std::vector<uint64_t> st_n(static_cast<size_t>(n_stages), 0u);
            struct PairAcc { uint64_t p_ok = 0, p_tot = 0; };
            std::vector<PairAcc> t_pacc(static_cast<size_t>(n_threads));
            const size_t vp_n = val_pair_cache.size();
            trainer_pool->run([&](int tid) {
                EvalT qeval_v(qw, use_qb, false);
                for (int st_id = tid; st_id < n_stages; st_id += n_threads) {
                    const auto& st_list = val_by_stage[static_cast<size_t>(st_id)];
                    double la = 0.0, ls = 0.0, lm = 0.0;
                    uint64_t lmn = 0u;
                    for (uint32_t vk : st_list) {
                        const auto& vc = val_cache[vk];
                        const Sample32& s = at_merged(val_idx[vk]);
                        const double pred = static_cast<double>(qeval_v.evaluate_stateless(s.P, s.O, static_cast<int>(vc.ply)).score)
                                          / static_cast<double>(SCORE_UNIT);
                        const double err = std::abs(pred - vc.target);
                        la += err;
                        ls += err * err;
                        if (vc.ply >= 30 && vc.ply <= 39) {
                            lm += err;
                            ++lmn;
                        }
                    }
                    st_abs[static_cast<size_t>(st_id)]     = la;
                    st_sq[static_cast<size_t>(st_id)]      = ls;
                    st_mid_abs[static_cast<size_t>(st_id)] = lm;
                    st_mid_n[static_cast<size_t>(st_id)]   = lmn;
                    st_n[static_cast<size_t>(st_id)]       = static_cast<uint64_t>(st_list.size());
                }
                auto& pa = t_pacc[static_cast<size_t>(tid)];
                const size_t p0 = (vp_n * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                const size_t p1 = (vp_n * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                for (size_t i = p0; i < p1; ++i) {
                    const auto& vp = val_pair_cache[i];
                    const Sample32& s1 = at_merged(val_pairs[i]);
                    const Sample32& s2 = at_merged(val_pairs[i] + 1ULL);
                    const int ply1 = std::clamp<int>(static_cast<int>(s1.ply), 0, EvalT::kNumPlies - 1);
                    const int ply2 = std::clamp<int>(static_cast<int>(s2.ply), 0, EvalT::kNumPlies - 1);
                    const double p1v = static_cast<double>(qeval_v.evaluate_stateless(s1.P, s1.O, ply1).score) / static_cast<double>(SCORE_UNIT);
                    const double p2v = static_cast<double>(qeval_v.evaluate_stateless(s2.P, s2.O, ply2).score) / static_cast<double>(SCORE_UNIT);
                    const double dv = static_cast<double>(vp.sg1) * p1v - static_cast<double>(vp.sg2) * p2v;
                    if ((vp.cmp > 0 && dv > 0.0) || (vp.cmp < 0 && dv < 0.0)) ++pa.p_ok;
                    ++pa.p_tot;
                }
            });
            double sum_abs = 0.0, sum_sq = 0.0, mid_abs = 0.0;
            uint64_t mid_n = 0u, p_ok = 0u, p_tot = 0u;
            for (int st = 0; st < n_stages; ++st) {
                sum_abs += st_abs[static_cast<size_t>(st)];
                sum_sq  += st_sq[static_cast<size_t>(st)];
                mid_abs += st_mid_abs[static_cast<size_t>(st)];
                mid_n   += st_mid_n[static_cast<size_t>(st)];
            }
            for (int t = 0; t < n_threads; ++t) {
                p_ok  += t_pacc[static_cast<size_t>(t)].p_ok;
                p_tot += t_pacc[static_cast<size_t>(t)].p_tot;
            }
            vr.count             = val_cache.size();
            vr.overall_mae_discs = sum_abs / static_cast<double>(vr.count);
            vr.overall_rmse      = std::sqrt(sum_sq / static_cast<double>(vr.count));
            vr.mid20_30_mae      = (mid_n > 0u) ? (mid_abs / static_cast<double>(mid_n)) : 0.0;
            vr.pair_acc          = (p_tot > 0u) ? (static_cast<double>(p_ok) / static_cast<double>(p_tot)) : 0.0;
            if (per_stage_mae) {
                per_stage_mae->assign(static_cast<size_t>(n_stages), 0.0);
                for (int st = 0; st < n_stages; ++st) {
                    (*per_stage_mae)[static_cast<size_t>(st)] =
                        (st_n[static_cast<size_t>(st)] > 0u)
                        ? (st_abs[static_cast<size_t>(st)] / static_cast<double>(st_n[static_cast<size_t>(st)]))
                        : 0.0;
                }
            }
            return vr;
        };

        if constexpr (EvalT::kPatternVer >= 3) {
            for (int st_id = 0; st_id < n_stages; ++st_id) {
                const auto& src = stages[static_cast<size_t>(st_id)];
                auto& dst       = qw->stages[static_cast<size_t>(st_id)];
                dst.linear_bias   = static_cast<int32_t>(std::llround(static_cast<double>(src.bias) * EvalT::kWeightScaleQ3));
                dst.stage_shift_a = stage_shifts[static_cast<size_t>(st_id)][0];
                dst.stage_shift_b = stage_shifts[static_cast<size_t>(st_id)][1];
                dst.stage_shift_c = stage_shifts[static_cast<size_t>(st_id)][2];
                for (int tid = 0; tid < kNumTypes; ++tid) {
                    const auto& ts = tbl.types[static_cast<size_t>(tid)];
                    const uint32_t sc = ts.state_count;
                    if (EvalT::v3_is_i16_type(tid)) {
                        int16_t* wp = dst.w_i16 + EvalT::kV3I16Off[static_cast<size_t>(tid)];
                        for (uint32_t s = 0; s < sc; ++s) {
                            const long v = std::lround(static_cast<double>(src.w[ts.w_offset + s]) * 1024.0);
                            wp[s] = static_cast<int16_t>(std::clamp<long>(v, -32767L, 32767L));
                        }
                    } else {
                        const uint8_t sh = EvalT::v3_stage_shift_for_type(dst, tid);
                        const double scale = static_cast<double>(EvalT::v3_scale_from_shift(sh));
                        int8_t* wp = dst.w_i8 + EvalT::kV3I8Off[static_cast<size_t>(tid)];
                        for (uint32_t s = 0; s < sc; ++s) {
                            const long v = std::lround(static_cast<double>(src.w[ts.w_offset + s]) * scale);
                            wp[s] = static_cast<int8_t>(std::clamp<long>(v, -127L, 127L));
                        }
                    }
                }
                for (int dp = 0; dp < kSurplusStates; ++dp) {
                    const long sv = std::lround(static_cast<double>(src.surplus[static_cast<size_t>(dp)]) * EvalT::kWeightScaleQ3);
                    dst.surplus[dp] = static_cast<int16_t>(std::clamp<long>(sv, -32767L, 32767L));
                }
                for (int m = 0; m < kParityStates; ++m) {
                    const long pv = std::lround(static_cast<double>(src.parity[static_cast<size_t>(m)]) * EvalT::kWeightScaleQ3);
                    dst.parity_lut[m] = static_cast<int16_t>(std::clamp<long>(pv, -32767L, 32767L));
                }
                for (int k = 0; k < kPotMobStates; ++k) {
                    const long pv = std::lround(static_cast<double>(src.potmob[static_cast<size_t>(k)]) * EvalT::kWeightScaleQ3);
                    dst.potmob_diff[k] = static_cast<int16_t>(std::clamp<long>(pv, -32767L, 32767L));
                }
                for (int k = 0; k < kEdgeStabStates; ++k) {
                    const long ev = std::lround(static_cast<double>(src.estab[static_cast<size_t>(k)]) * EvalT::kWeightScaleQ3);
                    dst.edge_stab_diff[k] = static_cast<int16_t>(std::clamp<long>(ev, -32767L, 32767L));
                }
                dst.qb_enabled = 0u;
                for (int j = 0; j < kQuadBilinearDim; ++j) dst.qb_w[j] = 0.0f;
            }
            if (built_ds32) {
                qw->ds_table32.assign(1u, *built_ds32);
                if (built_ds_pat_ext) qw->ds_pat_ext32.assign(1u, *built_ds_pat_ext);
                if (built_ds_l2)      qw->ds_l2_head.assign(1u, *built_ds_l2);
            } else if (built_ds) {
                qw->ds_table.assign(1u, *built_ds);
            } else if (built_fm8) {
                qw->fm_table8.assign(1u, *built_fm8);
                if (built_fm_v2_8) qw->fm_v2_head8.assign(1u, *built_fm_v2_8);
            } else if (built_fm16) {
                qw->fm_table.assign(1u, *built_fm16);
                if (built_fm_v2_16) qw->fm_v2_head.assign(1u, *built_fm_v2_16);
            }
            qw->symmetrize();

            // Post-Phase-1.5 int8 quantization bias correction on filtered training split (zero val leakage, 1T==4T deterministic)
            struct BcItem { uint64_t gidx; double wt; };
            std::vector<std::vector<BcItem>> bc_by_stage(static_cast<size_t>(n_stages));
            const size_t n_tr = train_idx.size();
            const size_t stride_bc = std::max<size_t>(1u, n_tr / 65536u) | 1u;
            for (size_t i = 0; i < n_tr; i += stride_bc) {
                const uint64_t gidx = train_idx[i];
                const Sample32& s = at_merged(gidx);
                double td = 0.0, wt = 0.0;
                if (!filter_and_weight_sample(gidx, s, td, wt)) continue;
                const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                bc_by_stage[static_cast<size_t>(stage_of(ply))].push_back(BcItem{gidx, wt});
            }
            trainer_pool->run([&](int tid) {
                EvalT qeval_lin(qw, has_built_nl, false);
                uint16_t eff[kNumPatterns];
                float g[kNumGroups];
                for (int st_id = tid; st_id < n_stages; st_id += n_threads) {
                    double bsum = 0.0, bw = 0.0;
                    for (const auto& bi : bc_by_stage[static_cast<size_t>(st_id)]) {
                        const Sample32& s = at_merged(bi.gidx);
                        const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                        EvalT::extract_indices(s.P, s.O, eff);
                        const uint8_t dp = static_cast<uint8_t>(bb::popcount(s.P));
                        const uint8_t pm = EvalT::quad_parity_mask(s.P, s.O);
                        const uint8_t po = EvalT::potmob_diff_idx(s.P, s.O);
                        const uint8_t es = EvalT::edge_stab_diff_idx(s.P, s.O);
                        double fp_raw = static_cast<double>(forward_hpf_linear(st_id, eff, g, dp, pm, po, es));
                        if (has_built_nl) {
                            uint8_t mm = 0u, om = 0u;
                            if (ds_uses_exact_mob()) {
                                mm = EvalT::mob_idx(bb::get_moves(s.P, s.O));
                                om = EvalT::mob_idx(bb::get_moves(s.O, s.P));
                            }
                            fp_raw += static_cast<double>(eval_built_fm_q3(st_id, eff, dp, pm, po, es, mm, om)) / 1024.0;
                        }
                        const double fp_lin = std::clamp(fp_raw, -64.0, 64.0);
                        const double qp_lin = static_cast<double>(qeval_lin.evaluate_stateless(s.P, s.O, ply).score) / static_cast<double>(SCORE_UNIT);
                        bsum += bi.wt * (fp_lin - qp_lin);
                        bw   += bi.wt;
                    }
                    if (bw > 0.0) {
                        const double mean_err = bsum / bw;
                        qw->stages[static_cast<size_t>(st_id)].linear_bias += static_cast<int32_t>(std::llround(mean_err * EvalT::kWeightScaleQ3));
                    }
                }
            });
            if (has_built_nl) {
                rep.nl_stages_enabled = rep.fm_stages_enabled;
                rep.phase2_val        = evaluate_quant_val_v3(true);
            }
        }

        // ---------------------------------------------------------------------
        // Phase 2a: L1 Spatial-Group Nonlinear Head (8 -> 4 SCReLU -> 1)
        //           Zero-initialized W2 residual; AdamW; enabled per-stage only if Val MAE improves
        // ---------------------------------------------------------------------
        if constexpr (EvalT::kPatternVer >= 3) {
            if constexpr (kHasQuadBilinear) {
                if (cfg.train_nl_head && !has_built_nl && cfg.phase2_epochs > 0) {
                std::vector<double> q_p1_st_mae(static_cast<size_t>(n_stages), 0.0);
                (void)evaluate_quant_val_v3(false, &q_p1_st_mae);
                const bool use_compact_qb = cfg.use_pcg && !lifted_samples.empty() && lifted_hmap != nullptr;
                std::vector<std::vector<uint64_t>> tr_by_stage;
                std::array<uint32_t, kNumPatterns> qb_pat_canon_off{};
                std::vector<uint32_t> qb_canon_rep;
                std::vector<int8_t>   qb_canon_grp;
                if (use_compact_qb) {
                    const HierParentMap& hm = *lifted_hmap;
                    for (int p = 0; p < kNumPatterns; ++p) {
                        qb_pat_canon_off[static_cast<size_t>(p)] = hm.type_canon_off[tbl.pats[static_cast<size_t>(p)].type_id];
                    }
                    qb_canon_rep.assign(hm.C_c, 0u);
                    qb_canon_grp.assign(hm.C_c, -1);
                    std::vector<uint8_t> seen(hm.C_c, 0u);
                    for (int t_id = 0; t_id < kNumTypes; ++t_id) {
                        const auto& ts = tbl.types[static_cast<size_t>(t_id)];
                        const int8_t grp = static_cast<int8_t>(EvalT::v3_group_of_type(t_id));
                        for (uint32_t s = 0; s < ts.state_count; ++s) {
                            const uint32_t raw = ts.w_offset + s;
                            const uint32_t cid = hm.raw_to_canon[raw];
                            if (!seen[cid]) {
                                seen[cid] = 1u;
                                qb_canon_rep[cid] = raw;
                                qb_canon_grp[cid] = grp;
                            }
                        }
                    }
                } else {
                    tr_by_stage.resize(static_cast<size_t>(n_stages));
                    for (uint64_t idx : train_idx) {
                        const Sample32& s = at_merged(idx);
                        double td = 0.0, wt = 0.0;
                        if (!filter_and_weight_sample(idx, s, td, wt)) continue;
                        const int bk = sample_ts_bound_kind(s);
                        if (bk == 1 || bk == -1) continue;
                        const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                        tr_by_stage[static_cast<size_t>(stage_of(ply))].push_back(idx);
                    }
                }

                auto compute_qb_from_w = [](const double w_pat[kNumPatterns],
                                            uint8_t pmask, uint8_t disc_p, uint8_t disc_o,
                                            double out_f[kQuadBilinearDim]) noexcept {
                    double e_side[4];
                    for (int s = 0; s < 4; ++s) {
                        e_side[s] = w_pat[0 + s] + w_pat[4 + s] + w_pat[56 + s];
                    }
                    const double d7_main = 0.5 * (w_pat[48] + w_pat[50]);
                    const double d7_anti = 0.5 * (w_pat[49] + w_pat[51]);
                    double vc[4], ve[4], vi[4], vp[4];
                    for (int q = 0; q < 4; ++q) {
                        const int q_prev = (q + 3) & 3;
                        const double cv = w_pat[8 + q] + w_pat[12 + q] + w_pat[16 + q]
                                        + w_pat[20 + q_prev] + w_pat[24 + q];
                        vc[q] = std::clamp(cv, -16.0, 16.0);
                        ve[q] = std::clamp(0.5 * (e_side[q] + e_side[q_prev]), -16.0, 16.0);
                        vi[q] = std::clamp(w_pat[28 + q] + ((q & 1) ? d7_anti : d7_main), -16.0, 16.0);
                        vp[q] = ((pmask >> q) & 1u) ? 1.0 : -1.0;
                    }
                    const double m_ctx = static_cast<double>(static_cast<int>(disc_p) - static_cast<int>(disc_o)) * 0.0625;
                    out_f[0] = 0.25 * (vc[0] * ve[0] + vc[1] * ve[1] + vc[2] * ve[2] + vc[3] * ve[3]);
                    out_f[1] = 0.25 * (vc[0] * vi[0] + vc[1] * vi[1] + vc[2] * vi[2] + vc[3] * vi[3]);
                    out_f[2] = 0.25 * (ve[0] * vi[0] + ve[1] * vi[1] + ve[2] * vi[2] + ve[3] * vi[3]);
                    out_f[3] = 0.25 * (vc[0] * vp[0] + vc[1] * vp[1] + vc[2] * vp[2] + vc[3] * vp[3]);
                    out_f[4] = 0.25 * (ve[0] * vp[0] + ve[1] * vp[1] + ve[2] * vp[2] + ve[3] * vp[3]);
                    out_f[5] = 0.25 * (vc[0] * vc[1] + vc[1] * vc[2] + vc[2] * vc[3] + vc[3] * vc[0]);
                    out_f[6] = 0.50 * (vc[0] * vc[2] + vc[1] * vc[3]);
                    out_f[7] = 0.25 * (vc[0] + vc[1] + vc[2] + vc[3]) * m_ctx;
                };

                trainer_pool->run([&](int tid) {
                    std::vector<float> fq_w;
                    for (int st_id = tid; st_id < n_stages; st_id += n_threads) {
                        auto& st = stages[static_cast<size_t>(st_id)];
                        for (int j = 0; j < kQuadBilinearDim; ++j) st.qb_w[j] = 0.0f;
                        st.qb_enabled = false;

                        const size_t n_st_s = use_compact_qb
                            ? (lifted_stage_off[static_cast<size_t>(st_id + 1)] - lifted_stage_off[static_cast<size_t>(st_id)])
                            : tr_by_stage[static_cast<size_t>(st_id)].size();
                        if (n_st_s < 16u) continue;

                        // Use finalized, symmetrized, bias-corrected quantized linear weights from qw->stages[st_id]
                        const auto& qtab = qw->stages[static_cast<size_t>(st_id)];
                        const float fq_bias = static_cast<float>(qtab.linear_bias) / 1024.0f;
                        std::array<float, kSurplusStates>  fq_surp{};
                        std::array<float, kParityStates>   fq_par{};
                        std::array<float, kPotMobStates>   fq_pot{};
                        std::array<float, kEdgeStabStates> fq_est{};
                        for (int i = 0; i < kSurplusStates; ++i)  fq_surp[static_cast<size_t>(i)] = static_cast<float>(qtab.surplus[static_cast<size_t>(i)]) / 1024.0f;
                        for (int i = 0; i < kParityStates; ++i)   fq_par[static_cast<size_t>(i)]  = static_cast<float>(qtab.parity_lut[static_cast<size_t>(i)]) / 1024.0f;
                        for (int i = 0; i < kPotMobStates; ++i)   fq_pot[static_cast<size_t>(i)]  = static_cast<float>(qtab.potmob_diff[static_cast<size_t>(i)]) / 1024.0f;
                        for (int i = 0; i < kEdgeStabStates; ++i) fq_est[static_cast<size_t>(i)]  = static_cast<float>(qtab.edge_stab_diff[static_cast<size_t>(i)]) / 1024.0f;

                        constexpr int D = kQuadBilinearDim;
                        struct QbRow {
                            float r;
                            float wt;
                            float f[D];
                        };
                        std::vector<QbRow> qb_rows;
                        qb_rows.reserve(n_st_s);

                        if (use_compact_qb) {
                            const uint32_t C_c = lifted_hmap->C_c;
                            fq_w.resize(C_c);
                            for (int t_id = 0; t_id < kNumTypes; ++t_id) {
                                const auto& ts = tbl.types[static_cast<size_t>(t_id)];
                                const uint32_t sc = ts.state_count;
                                if (EvalT::v3_is_i16_type(t_id)) {
                                    const int16_t* wp = qtab.w_i16 + EvalT::kV3I16Off[static_cast<size_t>(t_id)];
                                    for (uint32_t s = 0; s < sc; ++s) {
                                        fq_w[lifted_hmap->raw_to_canon[ts.w_offset + s]] = static_cast<float>(wp[s]) / 1024.0f;
                                    }
                                } else {
                                    const uint8_t sh = EvalT::v3_stage_shift_for_type(qtab, t_id);
                                    const float scale = static_cast<float>(EvalT::v3_scale_from_shift(sh));
                                    const int8_t* wp = qtab.w_i8 + EvalT::kV3I8Off[static_cast<size_t>(t_id)];
                                    for (uint32_t s = 0; s < sc; ++s) {
                                        fq_w[lifted_hmap->raw_to_canon[ts.w_offset + s]] = static_cast<float>(wp[s]) / scale;
                                    }
                                }
                            }
                            const size_t s_beg = lifted_stage_off[static_cast<size_t>(st_id)];
                            const size_t s_end = lifted_stage_off[static_cast<size_t>(st_id + 1)];
                            for (size_t idx_s = s_beg; idx_s < s_end; ++idx_s) {
                                const auto& cs = lifted_samples[idx_s];
                                double w_pat[kNumPatterns];
                                double lin = static_cast<double>(fq_bias
                                           + fq_surp[static_cast<size_t>(cs.disc_p)]
                                           + fq_par[static_cast<size_t>(cs.parity_idx)]
                                           + fq_pot[static_cast<size_t>(cs.potmob_idx)]
                                           + fq_est[static_cast<size_t>(cs.estab_idx)]);
                                for (int p = 0; p < kNumPatterns; ++p) {
                                    const double wp = static_cast<double>(fq_w[qb_pat_canon_off[static_cast<size_t>(p)] + cs.local_canon[p]]);
                                    w_pat[p] = wp;
                                    lin += wp;
                                }
                                double f[D];
                                compute_qb_from_w(w_pat, cs.pad[1], cs.disc_p, cs.pad[0], f);
                                QbRow row{};
                                row.r  = static_cast<float>(static_cast<double>(cs.target) - lin);
                                row.wt = cs.base_weight;
                                for (int d = 0; d < D; ++d) row.f[d] = static_cast<float>(f[d]);
                                qb_rows.push_back(row);
                            }
                        } else {
                            fq_w.resize(static_cast<size_t>(kTotalStates));
                            for (int t_id = 0; t_id < kNumTypes; ++t_id) {
                                const auto& ts = tbl.types[static_cast<size_t>(t_id)];
                                const uint32_t sc = ts.state_count;
                                if (EvalT::v3_is_i16_type(t_id)) {
                                    const int16_t* wp = qtab.w_i16 + EvalT::kV3I16Off[static_cast<size_t>(t_id)];
                                    for (uint32_t s = 0; s < sc; ++s) {
                                        fq_w[ts.w_offset + s] = static_cast<float>(wp[s]) / 1024.0f;
                                    }
                                } else {
                                    const uint8_t sh = EvalT::v3_stage_shift_for_type(qtab, t_id);
                                    const float scale = static_cast<float>(EvalT::v3_scale_from_shift(sh));
                                    const int8_t* wp = qtab.w_i8 + EvalT::kV3I8Off[static_cast<size_t>(t_id)];
                                    for (uint32_t s = 0; s < sc; ++s) {
                                        fq_w[ts.w_offset + s] = static_cast<float>(wp[s]) / scale;
                                    }
                                }
                            }
                            const auto& st_samples = tr_by_stage[static_cast<size_t>(st_id)];
                            for (uint64_t gidx : st_samples) {
                                const Sample32& s = at_merged(gidx);
                                double target_d = 0.0, wt = 0.0;
                                if (!filter_and_weight_sample(gidx, s, target_d, wt)) continue;
                                const int bk = sample_ts_bound_kind(s);
                                if (bk == 1 || bk == -1) continue;
                                const uint8_t dp = static_cast<uint8_t>(bb::popcount(s.P));
                                const uint8_t do_c = static_cast<uint8_t>(bb::popcount(s.O));
                                const uint8_t pm = EvalT::quad_parity_mask(s.P, s.O);
                                const uint8_t po = EvalT::potmob_diff_idx(s.P, s.O);
                                const uint8_t es = EvalT::edge_stab_diff_idx(s.P, s.O);
                                uint16_t eff[kNumPatterns];
                                EvalT::extract_indices(s.P, s.O, eff);
                                double w_pat[kNumPatterns];
                                double lin = static_cast<double>(fq_bias
                                           + fq_surp[static_cast<size_t>(dp)]
                                           + fq_par[static_cast<size_t>(pm)]
                                           + fq_pot[static_cast<size_t>(po)]
                                           + fq_est[static_cast<size_t>(es)]);
                                for (int p = 0; p < kNumPatterns; ++p) {
                                    const double wp = static_cast<double>(fq_w[tbl.w_off[static_cast<size_t>(p)] + eff[p]]);
                                    w_pat[p] = wp;
                                    lin += wp;
                                }
                                double f[D];
                                compute_qb_from_w(w_pat, pm, dp, do_c, f);
                                QbRow row{};
                                row.r  = static_cast<float>(target_d - lin);
                                row.wt = static_cast<float>(wt);
                                for (int d = 0; d < D; ++d) row.f[d] = static_cast<float>(f[d]);
                                qb_rows.push_back(row);
                            }
                        }
                        if (qb_rows.size() < 16u) continue;

                        double w_cur[D]{};
                        for (int irls = 0; irls < 3; ++irls) {
                            double A[D][D]{};
                            double b[D]{};
                            for (int d = 0; d < D; ++d) A[d][d] = 50.0; // L2 ridge prior

                            for (const auto& row : qb_rows) {
                                const double r = static_cast<double>(row.r);
                                double pred_qb = 0.0;
                                for (int d = 0; d < D; ++d) pred_qb += w_cur[d] * static_cast<double>(row.f[d]);
                                double w_eff = static_cast<double>(row.wt);
                                if (irls > 0) {
                                    const double e = std::abs(r - pred_qb);
                                    const double huber_d = 3.0;
                                    if (e > huber_d) w_eff *= (huber_d / e);
                                }
                                for (int i = 0; i < D; ++i) {
                                    const double wfi = w_eff * static_cast<double>(row.f[i]);
                                    b[i] += wfi * r;
                                    for (int j = i; j < D; ++j) A[i][j] += wfi * static_cast<double>(row.f[j]);
                                }
                            }
                            for (int i = 0; i < D; ++i) {
                                for (int j = 0; j < i; ++j) A[i][j] = A[j][i];
                            }
                            // Solve 8x8 SPD system via Gaussian elimination with partial pivoting
                            double M[D][D + 1];
                            for (int i = 0; i < D; ++i) {
                                for (int j = 0; j < D; ++j) M[i][j] = A[i][j];
                                M[i][D] = b[i];
                            }
                            bool ok = true;
                            for (int col = 0; col < D; ++col) {
                                int piv = col;
                                for (int row = col + 1; row < D; ++row) {
                                    if (std::abs(M[row][col]) > std::abs(M[piv][col])) piv = row;
                                }
                                if (std::abs(M[piv][col]) < 1.0e-12) { ok = false; break; }
                                if (piv != col) {
                                    for (int j = col; j <= D; ++j) std::swap(M[col][j], M[piv][j]);
                                }
                                const double inv_p = 1.0 / M[col][col];
                                for (int row = col + 1; row < D; ++row) {
                                    const double fac = M[row][col] * inv_p;
                                    for (int j = col; j <= D; ++j) M[row][j] -= fac * M[col][j];
                                }
                            }
                            if (!ok) break;
                            for (int i = D - 1; i >= 0; --i) {
                                double sum = M[i][D];
                                for (int j = i + 1; j < D; ++j) sum -= M[i][j] * w_cur[j];
                                w_cur[i] = std::clamp(sum / M[i][i], -2.0, 2.0);
                            }
                        }
                        for (int j = 0; j < D; ++j) {
                            const float qbw = static_cast<float>(w_cur[j]);
                            st.qb_w[j] = qbw;
                            qw->stages[static_cast<size_t>(st_id)].qb_w[j] = qbw;
                        }
                        st.qb_enabled = true;
                        qw->stages[static_cast<size_t>(st_id)].qb_enabled = 1u;
                    }
                });

                std::vector<double> q_p2_st_mae(static_cast<size_t>(n_stages), 0.0);
                (void)evaluate_quant_val_v3(true, &q_p2_st_mae);
                int enabled_cnt = 0;
                for (int st = 0; st < n_stages; ++st) {
                    if (q_p2_st_mae[static_cast<size_t>(st)] + 0.002 < q_p1_st_mae[static_cast<size_t>(st)]) {
                        stages[static_cast<size_t>(st)].qb_enabled = true;
                        qw->stages[static_cast<size_t>(st)].qb_enabled = 1u;
                        ++enabled_cnt;
                    } else {
                        stages[static_cast<size_t>(st)].qb_enabled = false;
                        qw->stages[static_cast<size_t>(st)].qb_enabled = 0u;
                        for (int j = 0; j < kQuadBilinearDim; ++j) {
                            stages[static_cast<size_t>(st)].qb_w[j] = 0.0f;
                            qw->stages[static_cast<size_t>(st)].qb_w[j] = 0.0f;
                        }
                    }
                }
                rep.nl_stages_enabled = enabled_cnt;
                rep.phase2_val = evaluate_quant_val_v3(true);
                } else if (!has_built_nl) {
                    rep.phase2_val = rep.phase1_val;
                }
            } else if (!has_built_nl) {
                rep.phase2_val = rep.phase1_val;
            }
        } else if (cfg.train_nl_head && cfg.phase2_epochs > 0) {
            std::normal_distribution<float> nd(0.0f, 0.25f);
            for (int st = 0; st < n_stages; ++st) {
                stages[static_cast<size_t>(st)].nl_enabled = true;
                for (int j = 0; j < kNlHidden; ++j) {
                    stages[static_cast<size_t>(st)].nl_b1[j] = 0.0f;
                    stages[static_cast<size_t>(st)].nl_w2[j] = 0.0f;
                    for (int k = 0; k < kNumGroups; ++k) stages[static_cast<size_t>(st)].nl_w1[j][k] = nd(rng_);
                }
            }

            const size_t p2_total = static_cast<size_t>(cfg.phase2_epochs) * batches_per_ep;
            size_t p2_b = 0;
            for (int ep = 0; ep < cfg.phase2_epochs; ++ep) {
                build_epoch_order(order);
                for (size_t b0 = 0; b0 < order.size(); b0 += step_sz) {
                    const size_t b1 = std::min(order.size(), b0 + step_sz);
                    const size_t bn = b1 - b0;
                    const double prog = static_cast<double>(p2_b) / static_cast<double>(std::max<size_t>(1, p2_total - 1));
                    const float lr = cfg.p2_lr_end + (cfg.p2_lr_start - cfg.p2_lr_end) *
                                     static_cast<float>(0.5 * (1.0 + std::cos(3.14159265358979323846 * prog)));
                    ++p2_b;

                    struct NlGrad {
                        float w1[kNlHidden][kNumGroups]{};
                        float b1[kNlHidden]{};
                        float w2[kNlHidden]{};
                        uint32_t cnt = 0;
                    };
                    std::vector<std::vector<NlGrad>> t_nl(static_cast<size_t>(n_threads), std::vector<NlGrad>(static_cast<size_t>(n_stages)));

                    auto worker = [&](int tid) {
                        const size_t s0 = b0 + (bn * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                        const size_t s1 = b0 + (bn * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                        auto& ng = t_nl[static_cast<size_t>(tid)];
                        for (size_t i = s0; i < s1; ++i) {
                            const uint64_t gidx = order[i];
                            const Sample32& s = at_merged(gidx);
                            double target_d = 0.0, wt_d = 0.0;
                            if (!filter_and_weight_sample(gidx, s, target_d, wt_d)) continue;
                            const int bk = sample_ts_bound_kind(s);
                            if (bk == 1 || bk == -1) continue;
                            const float wt = static_cast<float>(wt_d);
                            const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                            const int st_id = stage_of(ply);
                            uint16_t eff[kNumPatterns];
                            EvalT::extract_indices(s.P, s.O, eff);
                            float g[kNumGroups], a[kNlHidden], sv[kNlHidden];
                            const float lin = forward_hpf_linear(st_id, eff, g, bb::popcount(s.P));
                            const float nl  = forward_nl(stages[static_cast<size_t>(st_id)], g, a, sv);
                            const float dL_dy = wt * loss_grad_scalar(st_id, lin + nl, static_cast<float>(target_d));

                            float x[kNumGroups];
                            for (int k = 0; k < kNumGroups; ++k) x[k] = std::clamp(g[k], -31.875f, 31.875f);

                            auto& stg = ng[static_cast<size_t>(st_id)];
                            const auto& st = stages[static_cast<size_t>(st_id)];
                            stg.cnt++;
                            for (int j = 0; j < kNlHidden; ++j) {
                                stg.w2[j] += dL_dy * sv[j];
                                if (a[j] > 0.0f && a[j] < 15.875f) {
                                    const float dL_dz = dL_dy * st.nl_w2[j] * a[j];
                                    stg.b1[j] += dL_dz;
                                    for (int k = 0; k < kNumGroups; ++k) stg.w1[j][k] += dL_dz * x[k];
                                }
                            }
                        }
                    };

                    trainer_pool->run(worker);

                    for (int st_id = 0; st_id < n_stages; ++st_id) {
                        uint32_t tot_c = 0u;
                        for (int t = 0; t < n_threads; ++t) tot_c += t_nl[static_cast<size_t>(t)][static_cast<size_t>(st_id)].cnt;
                        if (tot_c == 0u) continue;
                        const float inv_c = 1.0f / static_cast<float>(tot_c);
                        auto& st = stages[static_cast<size_t>(st_id)];
                        ++st.nl_step;
                        const float bc1 = 1.0f - std::pow(kBeta1, static_cast<float>(std::min<uint32_t>(st.nl_step, 1000u)));
                        const float bc2 = 1.0f - std::pow(kBeta2, static_cast<float>(std::min<uint32_t>(st.nl_step, 10000u)));
                        auto upd = [&](float& p, float& m, float& v, float g_avg, float wd, float lim) {
                            m = kBeta1 * m + (1.0f - kBeta1) * g_avg;
                            v = kBeta2 * v + (1.0f - kBeta2) * g_avg * g_avg;
                            p = std::clamp(p * (1.0f - lr * wd) - lr * (m / bc1) / (std::sqrt(v / bc2) + kEps), -lim, lim);
                        };
                        for (int j = 0; j < kNlHidden; ++j) {
                            float gw2 = 0.0f, gb1 = 0.0f;
                            for (int t = 0; t < n_threads; ++t) {
                                gw2 += t_nl[static_cast<size_t>(t)][static_cast<size_t>(st_id)].w2[j];
                                gb1 += t_nl[static_cast<size_t>(t)][static_cast<size_t>(st_id)].b1[j];
                            }
                            upd(st.nl_w2[j], st.nl_w2_m[j], st.nl_w2_v[j], gw2 * inv_c, 5.0e-3f, 0.50f);
                            upd(st.nl_b1[j], st.nl_b1_m[j], st.nl_b1_v[j], gb1 * inv_c, 0.0f,   16.0f);
                            for (int k = 0; k < kNumGroups; ++k) {
                                float gw1 = 0.0f;
                                for (int t = 0; t < n_threads; ++t) gw1 += t_nl[static_cast<size_t>(t)][static_cast<size_t>(st_id)].w1[j][k];
                                upd(st.nl_w1[j][k], st.nl_w1_m[j][k], st.nl_w1_v[j][k], gw1 * inv_c, 1.0e-3f, 4.0f);
                            }
                        }
                    }
                }
            }

            std::vector<double> p2_st_mae(static_cast<size_t>(n_stages), 0.0);
            (void)evaluate_val(true, &p2_st_mae);
            int enabled_cnt = 0;
            for (int st = 0; st < n_stages; ++st) {
                if (p2_st_mae[static_cast<size_t>(st)] + 1.0e-4 < p1_st_mae[static_cast<size_t>(st)]) {
                    stages[static_cast<size_t>(st)].nl_enabled = true;
                    ++enabled_cnt;
                } else {
                    stages[static_cast<size_t>(st)].nl_enabled = false;
                }
            }
            rep.nl_stages_enabled = enabled_cnt;
            rep.phase2_val = evaluate_val(true);
        } else {
            rep.phase2_val = rep.phase1_val;
        }

        // Release lifted PCG buffers now that Phase 1.5 QAT and Phase 2a are complete
        lifted_hmap.reset();
        std::vector<CompactSample>().swap(lifted_samples);
        std::vector<size_t>().swap(lifted_stage_off);
        std::vector<CompactPair>().swap(lifted_pairs);
        std::vector<uint32_t>().swap(lifted_child_obs_cnt);

        // Build G x Z2 canonical orbit map for var states (matches EvalT::Weights::symmetrize())
        std::vector<uint32_t> var_raw_to_canon(static_cast<size_t>(kVarStates), 0u);
        {
            uint32_t pow3_arr[11];
            pow3_arr[0] = 1u;
            for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;
            for (int tid = 0; tid < kNumTypes; ++tid) {
                const auto& ts = tbl.types[static_cast<size_t>(tid)];
                if (!ts.has_var) continue;
                const int k = ts.num_cells;
                const uint32_t sc = ts.state_count;
                const uint32_t max_i = sc - 1u;
                uint8_t digits[10]{};
                auto min_orbit = [&](uint32_t s) noexcept -> uint32_t {
                    uint32_t tmp = s;
                    for (int i = 0; i < k; ++i) {
                        digits[i] = static_cast<uint8_t>(tmp % 3u);
                        tmp /= 3u;
                    }
                    uint32_t canon = s;
                    for (int si = 1; si < ts.num_stab; ++si) {
                        uint32_t ps = 0u;
                        for (int i = 0; i < k; ++i) {
                            ps += static_cast<uint32_t>(digits[ts.stab_perms[si][i]]) * pow3_arr[i];
                        }
                        if (ps < canon) canon = ps;
                    }
                    return canon;
                };
                for (uint32_t s = 0u; s < sc; ++s) {
                    const uint32_t cp = min_orbit(s);
                    const uint32_t cn = min_orbit(max_i - s);
                    var_raw_to_canon[ts.var_offset + s] = ts.var_offset + std::min(cp, cn);
                }
            }
        }

        // ---------------------------------------------------------------------
        // Phase 2b: Split uint8_t Heteroscedastic Uncertainty (var) on Val/OOF
        //           (G x Z2 canonical orbit unified + 80/20 OOF eval split)
        // ---------------------------------------------------------------------
        std::vector<std::vector<uint32_t>> var_cnt(static_cast<size_t>(n_stages), std::vector<uint32_t>(kVarStates, 0u));
        if (cfg.train_sigma && cfg.sigma_epochs > 0) {
            std::vector<double> stage_s_sq(static_cast<size_t>(n_stages), 0.0);
            std::vector<uint64_t> stage_ev_n(static_cast<size_t>(n_stages), 0u);
            trainer_pool->run([&](int tid) {
                std::unique_ptr<EvalT> qeval_sig;
                if constexpr (EvalT::kPatternVer >= 3) {
                    qeval_sig = std::make_unique<EvalT>(qw, cfg.train_nl_head || has_built_nl, false);
                }
                for (int st_id = tid; st_id < n_stages; st_id += n_threads) {
                    auto& st_samples = val_by_stage[static_cast<size_t>(st_id)];
                    if (st_samples.empty()) continue;
                    auto& st = stages[static_cast<size_t>(st_id)];
                    std::vector<float> st_abs_err(st_samples.size());
                    for (size_t j = 0; j < st_samples.size(); ++j) {
                        const uint32_t vk = st_samples[j];
                        const auto& vc = val_cache[vk];
                        if constexpr (EvalT::kPatternVer >= 3) {
                            const Sample32& s = at_merged(val_idx[vk]);
                            const double pred = static_cast<double>(qeval_sig->evaluate_stateless(s.P, s.O, static_cast<int>(vc.ply)).score)
                                              / static_cast<double>(SCORE_UNIT);
                            st_abs_err[j] = static_cast<float>(std::abs(pred - vc.target));
                        } else {
                            float g[kNumGroups];
                            float pred = forward_hpf_linear(st_id, vc.eff, g, vc.dp, vc.pmask, vc.pot_i, vc.stab_i);
                            if (st.nl_enabled) {
                                float a[kNlHidden], sv[kNlHidden];
                                pred += forward_nl(st, g, a, sv);
                            }
                            st_abs_err[j] = static_cast<float>(std::abs(static_cast<double>(pred) - vc.target));
                        }
                    }
                    const bool use_oof_split = (val_idx.size() >= 100u && st_samples.size() >= 5u);
                    std::vector<uint32_t> tr_perm, ev_list;
                    tr_perm.reserve(st_samples.size());
                    ev_list.reserve(st_samples.size());
                    for (size_t j = 0; j < st_samples.size(); ++j) {
                        if (use_oof_split) {
                            if ((j % 5u) == 0u) ev_list.push_back(static_cast<uint32_t>(j));
                            else                tr_perm.push_back(static_cast<uint32_t>(j));
                        } else {
                            tr_perm.push_back(static_cast<uint32_t>(j));
                            ev_list.push_back(static_cast<uint32_t>(j));
                        }
                    }
                    for (int ep = 0; ep < cfg.sigma_epochs; ++ep) {
                        std::mt19937_64 st_rng(
                            cfg.seed ^ (0x51A00000ULL + static_cast<uint64_t>(st_id) * 0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(ep)));
                        std::shuffle(tr_perm.begin(), tr_perm.end(), st_rng);
                        for (uint32_t pj : tr_perm) {
                            const auto& vc = val_cache[st_samples[pj]];
                            const float err = st_abs_err[pj];
                            const float target_var = std::min(err * err, 36.0f);

                            float pred_var = 0.0f;
                            for (int i = 0; i < kVarInsts; ++i) {
                                const uint8_t p = tbl.var_pat_idx[static_cast<size_t>(i)];
                                const uint32_t vo = var_raw_to_canon[tbl.var_off[static_cast<size_t>(i)] + vc.eff[p]];
                                pred_var += st.var[vo];
                                if (ep == 0) var_cnt[static_cast<size_t>(st_id)][vo] += 1u;
                            }
                            const float grad = (pred_var - target_var) / static_cast<float>(kVarInsts);
                            for (int i = 0; i < kVarInsts; ++i) {
                                const uint8_t p = tbl.var_pat_idx[static_cast<size_t>(i)];
                                const uint32_t vo = var_raw_to_canon[tbl.var_off[static_cast<size_t>(i)] + vc.eff[p]];
                                st.var_g2[vo] += grad * grad;
                                st.var[vo] = std::clamp(
                                    st.var[vo] - cfg.sigma_lr * grad / std::sqrt(st.var_g2[vo]),
                                    0.0f, 3.98f
                                );
                            }
                        }
                    }
                    double local_sq = 0.0;
                    for (uint32_t pj : ev_list) {
                        const auto& vc = val_cache[st_samples[pj]];
                        float pv = 0.0f;
                        for (int i = 0; i < kVarInsts; ++i) {
                            const uint8_t p = tbl.var_pat_idx[static_cast<size_t>(i)];
                            pv += st.var[var_raw_to_canon[tbl.var_off[static_cast<size_t>(i)] + vc.eff[p]]];
                        }
                        const double diff_sig = std::sqrt(std::max(0.0, static_cast<double>(pv))) - static_cast<double>(st_abs_err[pj]);
                        local_sq += diff_sig * diff_sig;
                    }
                    stage_s_sq[static_cast<size_t>(st_id)] = local_sq;
                    stage_ev_n[static_cast<size_t>(st_id)] = static_cast<uint64_t>(ev_list.size());
                }
            });
            double s_sq = 0.0;
            uint64_t ev_tot = 0u;
            for (int st_id = 0; st_id < n_stages; ++st_id) {
                s_sq   += stage_s_sq[static_cast<size_t>(st_id)];
                ev_tot += stage_ev_n[static_cast<size_t>(st_id)];
            }
            rep.sigma_rmse_discs = (ev_tot == 0u) ? 0.0 : std::sqrt(s_sq / static_cast<double>(ev_tot));
        }

        // ---------------------------------------------------------------------
        // Finalize quantized weights (for V3, linear + bias correction + QB are already in qw; write var[] only)
        // ---------------------------------------------------------------------
        uint64_t var_unseen_cnt = 0;
        uint64_t var_zero_cnt = 0;
        const uint64_t var_tot_cnt = static_cast<uint64_t>(n_stages) * static_cast<uint64_t>(kVarStates);
        for (int st_id = 0; st_id < n_stages; ++st_id) {
            const auto& src = stages[static_cast<size_t>(st_id)];
            auto& dst       = qw->stages[static_cast<size_t>(st_id)];
            if constexpr (EvalT::kPatternVer < 3) {
                dst.linear_bias = static_cast<int32_t>(std::llround(static_cast<double>(src.bias) * EvalT::kWeightScaleQ3));
                for (int i = 0; i < kTotalStates; ++i) {
                    const long v = std::lround(static_cast<double>(src.w[static_cast<size_t>(i)]) * EvalT::kWeightScaleQ3);
                    dst.w[i] = static_cast<int16_t>(std::clamp<long>(v, -32767L, 32767L));
                }
                if constexpr (kHasSurplus) {
                    for (int dp = 0; dp < kSurplusStates; ++dp) {
                        const long sv = std::lround(static_cast<double>(src.surplus[static_cast<size_t>(dp)]) * EvalT::kWeightScaleQ3);
                        dst.surplus[dp] = static_cast<int16_t>(std::clamp<long>(sv, -32767L, 32767L));
                    }
                }
                dst.nl_enabled = src.nl_enabled ? 1u : 0u;
                for (int j = 0; j < kNlHidden; ++j) {
                    dst.nl_b1[j] = static_cast<int32_t>(std::llround(static_cast<double>(src.nl_b1[j]) * 2048.0));
                    const long w2q = std::lround(static_cast<double>(src.nl_w2[j]) * EvalT::kWeightScaleQ3);
                    dst.nl_w2[j] = static_cast<int16_t>(std::clamp<long>(w2q, -32767L, 32767L));
                    for (int k = 0; k < kNumGroups; ++k) {
                        const long w1q = std::lround(static_cast<double>(src.nl_w1[j][k]) * 256.0);
                        dst.nl_w1[j][k] = static_cast<int16_t>(std::clamp<long>(w1q, -32767L, 32767L));
                    }
                }
            }
            const bool do_sigma = (cfg.train_sigma && cfg.sigma_epochs > 0);
            uint8_t* dst_var = qw->var_ptr(st_id);
            if (do_sigma) {
                double sum_wv = 0.0;
                uint64_t sum_c = 0;
                for (int i = 0; i < kVarStates; ++i) {
                    if (var_raw_to_canon[static_cast<size_t>(i)] != static_cast<uint32_t>(i)) continue;
                    const uint32_t vc = var_cnt[static_cast<size_t>(st_id)][static_cast<size_t>(i)];
                    if (vc > 0u) {
                        sum_wv += static_cast<double>(vc) * static_cast<double>(src.var[static_cast<size_t>(i)]);
                        sum_c  += vc;
                    }
                }
                const double v_stage = (sum_c > 0) ? (sum_wv / static_cast<double>(sum_c)) : (16.0 / 32.0);
                for (int i = 0; i < kVarStates; ++i) {
                    if (var_raw_to_canon[static_cast<size_t>(i)] != static_cast<uint32_t>(i)) continue;
                    const uint32_t vc = var_cnt[static_cast<size_t>(st_id)][static_cast<size_t>(i)];
                    const double n = static_cast<double>(vc);
                    const double v_eb  = (n * static_cast<double>(src.var[static_cast<size_t>(i)]) + 16.0 * v_stage) / (n + 16.0);
                    const double v_exp = v_eb * (1.0 + 0.35 * (8.0 / (n + 8.0)));
                    const long vq = std::lround(v_exp * EvalT::kVarScaleQ6);
                    dst_var[i] = static_cast<uint8_t>(std::clamp<long>(vq, 1L, 255L));
                }
                for (int i = 0; i < kVarStates; ++i) {
                    const uint32_t c = var_raw_to_canon[static_cast<size_t>(i)];
                    dst_var[i] = dst_var[c];
                    if (var_cnt[static_cast<size_t>(st_id)][c] == 0u) ++var_unseen_cnt;
                    if (dst_var[i] == 0u) ++var_zero_cnt;
                }
            } else {
                std::memset(dst_var, 0, static_cast<size_t>(kVarStates));
                var_unseen_cnt += static_cast<uint64_t>(kVarStates);
                var_zero_cnt   += static_cast<uint64_t>(kVarStates);
            }
        }
        if constexpr (EvalT::kPatternVer < 3) {
            qw->symmetrize();
        }
        std::printf("P2CoreExport: var_unseen(n==0)=%llu / %llu (%.2f%%), var==0=%llu\n",
                    static_cast<unsigned long long>(var_unseen_cnt),
                    static_cast<unsigned long long>(var_tot_cnt),
                    100.0 * static_cast<double>(var_unseen_cnt) / static_cast<double>(var_tot_cnt),
                    static_cast<unsigned long long>(var_zero_cnt));

        // Quantization RMS audit on val subset
        EvalT qeval(qw, true, true);
        double q_sq = 0.0;
        const size_t q_n = std::min<size_t>(val_idx.size(), 4096u);
        for (size_t i = 0; i < q_n; ++i) {
            const Sample32& s = at_merged(val_idx[i]);
            const auto& vc = val_cache[i];
            const int st_id = static_cast<int>(vc.stage);
            float g[kNumGroups];
            float fp = forward_hpf_linear(st_id, vc.eff, g, vc.dp, vc.pmask, vc.pot_i, vc.stab_i);
            if constexpr (EvalT::kPatternVer >= 3) {
                if (has_built_nl) {
                    fp += static_cast<float>(eval_built_fm_q3(st_id, vc.eff, vc.dp, vc.pmask, vc.pot_i, vc.stab_i, vc.my_mob, vc.opp_mob)) / 1024.0f;
                } else if constexpr (kHasQuadBilinear) {
                    if (stages[static_cast<size_t>(st_id)].qb_enabled) {
                        fp += forward_qb_fp32(stages[static_cast<size_t>(st_id)], vc.eff, vc.pmask, vc.dp, vc.do_c);
                    }
                }
            } else if (stages[static_cast<size_t>(st_id)].nl_enabled) {
                float a[kNlHidden], sv[kNlHidden];
                fp += forward_nl(stages[static_cast<size_t>(st_id)], g, a, sv);
            }
            fp = std::clamp(fp, -64.0f, 64.0f);
            qeval.reset(s.P, s.O);
            const double qp = static_cast<double>(qeval.evaluate(s.P, s.O, static_cast<int>(vc.ply)).score) / static_cast<double>(SCORE_UNIT);
            const double d = qp - static_cast<double>(fp);
            q_sq += d * d;
        }
        rep.quant_rms_discs = std::sqrt(q_sq / static_cast<double>(std::max<size_t>(1, q_n)));
        rep.quant_passed    = (rep.quant_rms_discs < (EvalT::kPatternVer >= 3 ? 0.28 : 0.25));

        if constexpr (EvalT::kPatternVer >= 3) {
            double sa = 0.0, sb = 0.0, sc = 0.0;
            for (int st_id = 0; st_id < n_stages; ++st_id) {
                sa += static_cast<double>(qw->stages[static_cast<size_t>(st_id)].stage_shift_a);
                sb += static_cast<double>(qw->stages[static_cast<size_t>(st_id)].stage_shift_b);
                sc += static_cast<double>(qw->stages[static_cast<size_t>(st_id)].stage_shift_c);
            }
            const double inv_n = 1.0 / static_cast<double>(std::max(1, n_stages));
            rep.avg_shift_a = sa * inv_n;
            rep.avg_shift_b = sb * inv_n;
            rep.avg_shift_c = sc * inv_n;
        }

        // Post-quantization Val MAE / RMSE / mid20_30 / PairAcc audit (v1/v2/v3)
        {
            struct QValAcc {
                double sum_abs = 0.0, sum_sq = 0.0, mid_abs = 0.0;
                uint64_t mid_n = 0, p_ok = 0, p_tot = 0;
            };
            std::vector<QValAcc> t_acc(static_cast<size_t>(n_threads));
            const size_t vn = val_idx.size();
            const size_t vp_lim = std::min<size_t>(val_pairs.size(), 20000u);
            trainer_pool->run([&](int tid) {
                EvalT qeval_val(qw, cfg.train_nl_head || has_built_nl, false);
                auto& acc = t_acc[static_cast<size_t>(tid)];
                const size_t i0 = (vn * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                const size_t i1 = (vn * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                for (size_t i = i0; i < i1; ++i) {
                    const Sample32& s = at_merged(val_idx[i]);
                    double target = 0.0;
                    (void)compute_p2core_sample_weight_and_target(s, target, cfg.continuous_w_fin);
                    const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                    const double pred = static_cast<double>(qeval_val.evaluate_stateless(s.P, s.O, ply).score)
                                      / static_cast<double>(SCORE_UNIT);
                    const double err = std::abs(pred - target);
                    acc.sum_abs += err;
                    acc.sum_sq  += err * err;
                    if (ply >= 30 && ply <= 39) { acc.mid_abs += err; ++acc.mid_n; }
                }
                const size_t p0 = (vp_lim * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                const size_t p1 = (vp_lim * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                for (size_t i = p0; i < p1; ++i) {
                    const Sample32& s1 = at_merged(val_pairs[i]);
                    const Sample32& s2 = at_merged(val_pairs[i] + 1ULL);
                    const int ply1 = std::clamp<int>(static_cast<int>(s1.ply), 0, EvalT::kNumPlies - 1);
                    const int ply2 = std::clamp<int>(static_cast<int>(s2.ply), 0, EvalT::kNumPlies - 1);
                    const double p1v = static_cast<double>(qeval_val.evaluate_stateless(s1.P, s1.O, ply1).score)
                                     / static_cast<double>(SCORE_UNIT);
                    const double p2v = static_cast<double>(qeval_val.evaluate_stateless(s2.P, s2.O, ply2).score)
                                     / static_cast<double>(SCORE_UNIT);
                    const double sg1 = ((s1.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0 : 1.0;
                    const double sg2 = ((s2.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0 : 1.0;
                    const double dv  = sg1 * p1v - sg2 * p2v;
                    if ((s1.root_q_q8 > s2.root_q_q8 && dv > 0.0) ||
                        (s2.root_q_q8 > s1.root_q_q8 && dv < 0.0)) ++acc.p_ok;
                    ++acc.p_tot;
                }
            });
            P2CoreValReport qvr{};
            double sum_abs = 0.0, sum_sq = 0.0, mid_abs = 0.0;
            uint64_t mid_n = 0, p_ok = 0, p_tot = 0;
            for (int t = 0; t < n_threads; ++t) {
                const auto& acc = t_acc[static_cast<size_t>(t)];
                sum_abs += acc.sum_abs;
                sum_sq  += acc.sum_sq;
                mid_abs += acc.mid_abs;
                mid_n   += acc.mid_n;
                p_ok    += acc.p_ok;
                p_tot   += acc.p_tot;
            }
            qvr.count             = val_idx.size();
            qvr.overall_mae_discs = (qvr.count > 0) ? (sum_abs / static_cast<double>(qvr.count)) : 0.0;
            qvr.overall_rmse      = (qvr.count > 0) ? std::sqrt(sum_sq / static_cast<double>(qvr.count)) : 0.0;
            qvr.mid20_30_mae      = (mid_n > 0) ? (mid_abs / static_cast<double>(mid_n)) : 0.0;
            qvr.pair_acc          = (p_tot > 0) ? (static_cast<double>(p_ok) / static_cast<double>(p_tot)) : 0.0;
            rep.quant_val         = qvr;
        }

        // Post-quantization 1-ply eval jitter audit (ply 12..41, max 2048 deterministic strided samples)
        if (!val_idx.empty()) {
            const size_t vn = val_idx.size();
            const size_t buckets = std::min<size_t>(vn, 2048u);
            std::vector<detail::EvalJitterPos> jpos;
            jpos.reserve(buckets);
            for (size_t b = 0; b < buckets; ++b) {
                const size_t i0 = (b * vn) / buckets;
                const size_t i1 = ((b + 1u) * vn) / buckets;
                for (size_t i = i0; i < i1; ++i) {
                    const Sample32& s = at_merged(val_idx[i]);
                    const int ply = static_cast<int>(s.ply);
                    if (ply < 12 || ply > 41) continue;
                    if (bb::get_moves(s.P, s.O) == 0ULL) continue;
                    jpos.push_back(detail::EvalJitterPos{s.P, s.O, ply});
                    break;
                }
            }
            if (!jpos.empty()) {
                EvalT qeval_jit(qw, cfg.train_nl_head || has_built_nl, false);
                const auto js = detail::compute_eval_jitter_1ply(qeval_jit, jpos);
                rep.eval_jitter_discs   = js.mean_all;
                rep.eval_jitter_eg19_26 = js.mean_eg19_26;
            }
        }

        rep.saved           = qw->save(out_path);
        rep.elapsed_sec     = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return rep;
    }

private:
    static inline uint64_t splitmix64(uint64_t x) noexcept {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    std::mt19937_64 rng_;
};

using P2CoreTrainer   = P2CoreTrainerT<p2c::eval::P2CoreEval>;
using P2CoreV2Trainer = P2CoreTrainerT<p2c::eval::P2CoreV2Eval>;
using P2CoreV3Trainer = P2CoreTrainerT<p2c::eval::P2CoreV3Eval>;
using P2CoreV4Trainer = P2CoreTrainerT<p2c::eval::P2CoreV4Eval>;

} // namespace p2c::train
