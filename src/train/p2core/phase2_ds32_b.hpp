
                                    if (++sc.w_gen == 0u) {
                                        std::fill(sc.w_stamp.begin(), sc.w_stamp.end(), 0u);
                                        sc.w_gen = 1u;
                                    }
                                    sc.w_touched.clear();
                                    double   sp_sum[kSurplusStates]{};   uint32_t sp_cnt[kSurplusStates]{};
                                    double   sp_psum[kSurplusStates]{};  uint32_t sp_pcnt[kSurplusStates]{};
                                    double   pa_sum[kParityStates]{};    uint32_t pa_cnt[kParityStates]{};
                                    double   pa_psum[kParityStates]{};   uint32_t pa_pcnt[kParityStates]{};
                                    double   po_sum[kPotMobStates]{};    uint32_t po_cnt[kPotMobStates]{};
                                    double   po_psum[kPotMobStates]{};   uint32_t po_pcnt[kPotMobStates]{};
                                    double   es_sum[kEdgeStabStates]{};  uint32_t es_cnt[kEdgeStabStates]{};
                                    double   es_psum[kEdgeStabStates]{}; uint32_t es_pcnt[kEdgeStabStates]{};
                                    double   b_sum = 0.0;                uint32_t b_cnt = 0u;
                                    double   b_psum = 0.0;               uint32_t b_pcnt = 0u;

                                    auto ingest_jlin = [&](const std::vector<JointLinGradRec>& vec, bool is_pair) {
                                        for (const auto& rec : vec) {
                                            const double gd = static_cast<double>(rec.g);
                                            switch (rec.kind) {
                                                case 0u: {
                                                    const uint32_t cid = rec.idx;
                                                    if (sc.w_stamp[cid] != sc.w_gen) {
                                                        sc.w_stamp[cid] = sc.w_gen;
                                                        sc.w_sum[cid]   = 0.0;
                                                        sc.w_cnt[cid]   = 0u;
                                                        if (do_jpair) {
                                                            sc.w_pair_sum[cid] = 0.0;
                                                            sc.w_pair_cnt[cid] = 0u;
                                                        }
                                                        sc.w_touched.push_back(cid);
                                                    }
                                                    if (is_pair) {
                                                        sc.w_pair_sum[cid] += gd;
                                                        sc.w_pair_cnt[cid] += 1u;
                                                    } else {
                                                        sc.w_sum[cid] += gd;
                                                        sc.w_cnt[cid] += 1u;
                                                    }
                                                    break;
                                                }
                                                case 1u: if (is_pair) { sp_psum[rec.idx] += gd; sp_pcnt[rec.idx] += 1u; } else { sp_sum[rec.idx] += gd; sp_cnt[rec.idx] += 1u; } break;
                                                case 2u: if (is_pair) { pa_psum[rec.idx] += gd; pa_pcnt[rec.idx] += 1u; } else { pa_sum[rec.idx] += gd; pa_cnt[rec.idx] += 1u; } break;
                                                case 3u: if (is_pair) { po_psum[rec.idx] += gd; po_pcnt[rec.idx] += 1u; } else { po_sum[rec.idx] += gd; po_cnt[rec.idx] += 1u; } break;
                                                case 4u: if (is_pair) { es_psum[rec.idx] += gd; es_pcnt[rec.idx] += 1u; } else { es_sum[rec.idx] += gd; es_cnt[rec.idx] += 1u; } break;
                                                default: if (is_pair) { b_psum           += gd; b_pcnt           += 1u; } else { b_sum           += gd; b_cnt           += 1u; } break;
                                            }
                                        }
                                    };
                                    for (int t = 0; t < n_threads; ++t) {
                                        ingest_jlin(t_jlin_grads[static_cast<size_t>(t)][static_cast<size_t>(st)], false);
                                    }
                                    if (n_pr > 0u) {
                                        for (int t = 0; t < n_threads; ++t) {
                                            ingest_jlin(t_jlin_pair_grads[static_cast<size_t>(t)][static_cast<size_t>(st)], true);
                                        }
                                    }

                                    auto& jl = j_lin[static_cast<size_t>(st)];
                                    for (uint32_t cid : sc.w_touched) {
                                        const uint32_t wc = sc.w_cnt[cid];
                                        const uint32_t pc = do_jpair ? sc.w_pair_cnt[cid] : 0u;
                                        const float s_avg = (wc > 0u) ? static_cast<float>(sc.w_sum[cid] / static_cast<double>(wc)) : 0.0f;
                                        const float p_avg = (pc > 0u) ? static_cast<float>(sc.w_pair_sum[cid] / static_cast<double>(pc)) : 0.0f;
                                        const float g_avg = s_avg + p_avg + cfg.fm_joint_anchor_reg * (jl.w_canon[cid] - jl.w_anchor[cid]);
                                        adamw_update(jl.w_canon[cid], jl.w_m[cid], jl.w_v[cid], jl.w_step[cid],
                                                     g_avg, lr_lin, 0.0f, 31.5f);
                                    }
                                    for (int i = 0; i < kSurplusStates; ++i) {
                                        if ((sp_cnt[i] | sp_pcnt[i]) == 0u) continue;
                                        const float s_avg = (sp_cnt[i]  > 0u) ? static_cast<float>(sp_sum[i]  / static_cast<double>(sp_cnt[i]))  : 0.0f;
                                        const float p_avg = (sp_pcnt[i] > 0u) ? static_cast<float>(sp_psum[i] / static_cast<double>(sp_pcnt[i])) : 0.0f;
                                        const float g_avg = s_avg + p_avg + cfg.fm_joint_anchor_reg * (jl.surplus[i] - jl.surplus_anchor[i]);
                                        adamw_update(jl.surplus[i], jl.surplus_m[i], jl.surplus_v[i], jl.surplus_step[i],
                                                     g_avg, lr_lin, 0.0f, 31.5f);
                                    }
                                    for (int i = 0; i < kParityStates; ++i) {
                                        if ((pa_cnt[i] | pa_pcnt[i]) == 0u) continue;
                                        const float s_avg = (pa_cnt[i]  > 0u) ? static_cast<float>(pa_sum[i]  / static_cast<double>(pa_cnt[i]))  : 0.0f;
                                        const float p_avg = (pa_pcnt[i] > 0u) ? static_cast<float>(pa_psum[i] / static_cast<double>(pa_pcnt[i])) : 0.0f;
                                        const float g_avg = s_avg + p_avg + cfg.fm_joint_anchor_reg * (jl.parity[i] - jl.parity_anchor[i]);
                                        adamw_update(jl.parity[i], jl.parity_m[i], jl.parity_v[i], jl.parity_step[i],
                                                     g_avg, lr_lin, 0.0f, 31.5f);
                                    }
                                    for (int i = 0; i < kPotMobStates; ++i) {
                                        if ((po_cnt[i] | po_pcnt[i]) == 0u) continue;
                                        const float s_avg = (po_cnt[i]  > 0u) ? static_cast<float>(po_sum[i]  / static_cast<double>(po_cnt[i]))  : 0.0f;
                                        const float p_avg = (po_pcnt[i] > 0u) ? static_cast<float>(po_psum[i] / static_cast<double>(po_pcnt[i])) : 0.0f;
                                        const float g_avg = s_avg + p_avg + cfg.fm_joint_anchor_reg * (jl.potmob[i] - jl.potmob_anchor[i]);
                                        adamw_update(jl.potmob[i], jl.potmob_m[i], jl.potmob_v[i], jl.potmob_step[i],
                                                     g_avg, lr_lin, 0.0f, 31.5f);
                                    }
                                    for (int i = 0; i < kEdgeStabStates; ++i) {
                                        if ((es_cnt[i] | es_pcnt[i]) == 0u) continue;
                                        const float s_avg = (es_cnt[i]  > 0u) ? static_cast<float>(es_sum[i]  / static_cast<double>(es_cnt[i]))  : 0.0f;
                                        const float p_avg = (es_pcnt[i] > 0u) ? static_cast<float>(es_psum[i] / static_cast<double>(es_pcnt[i])) : 0.0f;
                                        const float g_avg = s_avg + p_avg + cfg.fm_joint_anchor_reg * (jl.estab[i] - jl.estab_anchor[i]);
                                        adamw_update(jl.estab[i], jl.estab_m[i], jl.estab_v[i], jl.estab_step[i],
                                                     g_avg, lr_lin, 0.0f, 31.5f);
                                    }
                                    if ((b_cnt | b_pcnt) > 0u) {
                                        const float s_avg = (b_cnt  > 0u) ? static_cast<float>(b_sum  / static_cast<double>(b_cnt))  : 0.0f;
                                        const float p_avg = (b_pcnt > 0u) ? static_cast<float>(b_psum / static_cast<double>(b_pcnt)) : 0.0f;
                                        const float g_avg = s_avg + p_avg;
                                        adamw_update(jl.bias, jl.bias_m, jl.bias_v, jl.bias_step,
                                                     g_avg, lr_lin, 0.0f, 31.5f);
                                    }
                                }
                            });
                            if (n_pr > 0u) jp_cursor = (jp_cursor + n_pr) % jp_order.size();
                        }
                    }

                    trainer_pool->run([&](int tid) {
                        for (int st = tid; st < n_stages; st += n_threads) {
                            apply_jlin_to_stage(st, false);
                        }
                    });
                }

                // Evaluate per-stage Dual-SCReLU validation MAE for stage gating
                std::vector<double> ds_st_abs(static_cast<size_t>(n_stages), 0.0);
                std::vector<uint64_t> ds_st_n(static_cast<size_t>(n_stages), 0u);
                if (!val_cache.empty()) {
                    struct DsValAcc { std::vector<double> abs; std::vector<uint64_t> cnt; };
                    std::vector<DsValAcc> t_vacc(static_cast<size_t>(n_threads));
                    for (auto& va : t_vacc) {
                        va.abs.assign(static_cast<size_t>(n_stages), 0.0);
                        va.cnt.assign(static_cast<size_t>(n_stages), 0u);
                    }
                    const size_t vc_n = val_cache.size();
                    trainer_pool->run([&](int tid) {
                        auto& va = t_vacc[static_cast<size_t>(tid)];
                        float g_grp[kNumGroups];
                        uint32_t frows[34];
                        const size_t i0 = (vc_n * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                        const size_t i1 = (vc_n * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                        for (size_t i = i0; i < i1; ++i) {
                            const auto& vc = val_cache[i];
                            const int st_id = static_cast<int>(vc.stage);
                            const float pred_lin = forward_hpf_linear(
                                st_id, vc.eff, g_grp, vc.dp, vc.pmask, vc.pot_i, vc.stab_i);
                            extract_ds_rows(vc.eff, vc.dp, kParityCanon[vc.pmask], vc.pot_i, vc.stab_i,
                                            vc.my_mob, vc.opp_mob, frows);
                            float S[kRank], s_clamped[kRank];
                            const float ds_out = forward_ds_only(st_id, frows, vc.my_mob, vc.opp_mob, S, s_clamped);
                            const double err = std::abs(static_cast<double>(pred_lin + ds_out) - vc.target);
                            va.abs[static_cast<size_t>(st_id)] += err;
                            va.cnt[static_cast<size_t>(st_id)] += 1u;
                        }
                    });
                    for (int t = 0; t < n_threads; ++t) {
                        for (int st = 0; st < n_stages; ++st) {
                            ds_st_abs[static_cast<size_t>(st)] += t_vacc[static_cast<size_t>(t)].abs[static_cast<size_t>(st)];
                            ds_st_n[static_cast<size_t>(st)]   += t_vacc[static_cast<size_t>(t)].cnt[static_cast<size_t>(st)];
                        }
                    }
                }
                double tot_ds_abs = 0.0;
                uint64_t tot_ds_n = 0u;
                std::vector<uint8_t> st_en(static_cast<size_t>(n_stages), 0u);
                int en_cnt = 0;
                for (int st = 0; st < n_stages; ++st) {
                    tot_ds_abs += ds_st_abs[static_cast<size_t>(st)];
                    tot_ds_n   += ds_st_n[static_cast<size_t>(st)];
                    const double st_mae = (ds_st_n[static_cast<size_t>(st)] > 0u)
                        ? (ds_st_abs[static_cast<size_t>(st)] / static_cast<double>(ds_st_n[static_cast<size_t>(st)]))
                        : 1e9;
                    if (ds_st_n[static_cast<size_t>(st)] > 0u && st_mae <= p1_st_mae[static_cast<size_t>(st)] + 0.001) {
                        st_en[static_cast<size_t>(st)] = 1u;
                        ++en_cnt;
                    } else {
                        for (int f = 0; f < kRank; ++f) {
                            ds_rows[row_wpos + static_cast<uint32_t>(st)].w[f] = 0.0f;
                            ds_rows[row_wneg + static_cast<uint32_t>(st)].w[f] = 0.0f;
                            ds_rows[row_bias + static_cast<uint32_t>(st)].w[f] = 0.0f;
                        }
                        if (use_mob) {
                            std::fill(std::begin(ds_lin_mob[static_cast<size_t>(st)].w),
                                      std::end(ds_lin_mob[static_cast<size_t>(st)].w), 0.0f);
                        }
                        if (use_l2) {
                            auto& l2s = ds_l2[static_cast<size_t>(st)];
                            std::memset(l2s.w1, 0, sizeof(l2s.w1));
                            std::memset(l2s.b1, 0, sizeof(l2s.b1));
                            std::memset(l2s.w2, 0, sizeof(l2s.w2));
                        }
                        if (do_joint) apply_jlin_to_stage(st, true);
                    }
                }
                rep.fm_stages_enabled = en_cnt;
                rep.fm_val_mae_discs  = (tot_ds_n > 0u) ? (tot_ds_abs / static_cast<double>(tot_ds_n)) : 0.0;
                if (do_joint) rep.fm_joint_val_mae_discs = rep.fm_val_mae_discs;
                if (use_own && !val_idx.empty()) {
                    std::vector<uint64_t> own_val_ids;
                    own_val_ids.reserve(std::min<size_t>(val_idx.size(), 16384u));
                    const size_t stride_o = std::max<size_t>(1u, val_idx.size() / 16384u);
                    for (size_t i = 0; i < val_idx.size() && own_val_ids.size() < 16384u; i += stride_o) {
                        if (ownership_at_merged(val_idx[i]).valid()) {
                            own_val_ids.push_back(val_idx[i]);
                        }
                    }
                    if (!own_val_ids.empty()) {
                        std::vector<double>   t_omae(static_cast<size_t>(n_threads), 0.0);
                        std::vector<uint64_t> t_ocnt(static_cast<size_t>(n_threads), 0u);
                        const size_t ov_n = own_val_ids.size();
                        trainer_pool->run([&](int tid) {
                            detail::OwnAuxGradAcc<kRank> dummy_acc{};
                            uint16_t eff[kNumPatterns];
                            uint32_t frows[34];
                            float S[kRank], sc[kRank];
                            float dummy_S[kRank], dummy_Q[kRank], dummy_gv[16][kRank];
                            const float* v_inst[16];
                            const size_t i0 = (ov_n * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                            const size_t i1 = (ov_n * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                            double sum_m = 0.0;
                            uint64_t cnt_m = 0u;
                            for (size_t i = i0; i < i1; ++i) {
                                const uint64_t gidx = own_val_ids[i];
                                const Sample32& s = at_merged(gidx);
                                const Ownership16 own = ownership_at_merged(gidx);
                                if (!own.valid()) continue;
                                const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                                const int st_id = stage_of(ply);
                                const uint8_t dp = static_cast<uint8_t>(std::clamp(bb::popcount(s.P), 0, kSurplusStates - 1));
                                const uint8_t par_i = kParityCanon[EvalT::quad_parity_mask(s.P, s.O)];
                                const uint8_t pot_i = EvalT::potmob_diff_idx(s.P, s.O);
                                const uint8_t est_i = EvalT::edge_stab_diff_idx(s.P, s.O);
                                uint8_t mm = 0u, om = 0u;
                                if (use_mob) {
                                    mm = EvalT::mob_idx(bb::get_moves(s.P, s.O));
                                    om = EvalT::mob_idx(bb::get_moves(s.O, s.P));
                                }
                                EvalT::extract_indices(s.P, s.O, eff);
                                extract_ds_rows(eff, dp, par_i, pot_i, est_i, mm, om, frows);
                                (void)forward_ds_only(st_id, frows, mm, om, S, sc);
                                for (int k = 0; k < 16; ++k) v_inst[k] = ds_rows[frows[k]].w;
                                sum_m += detail::eval_fm_ownership_aux_loss_grad<kRank>(
                                    sc, q_zero, v_inst, own, 0.0f, own_ltbl,
                                    own_gw, own_gb, own_lw, own_lb, dummy_acc,
                                    dummy_S, dummy_Q, dummy_gv);
                                ++cnt_m;
                            }
                            t_omae[static_cast<size_t>(tid)] = sum_m;
                            t_ocnt[static_cast<size_t>(tid)] = cnt_m;
                        });
                        double tot_om = 0.0;
                        uint64_t tot_oc = 0u;
                        for (int t = 0; t < n_threads; ++t) {
                            tot_om += t_omae[static_cast<size_t>(t)];
                            tot_oc += t_ocnt[static_cast<size_t>(t)];
                        }
                        if (tot_oc > 0u) rep.fm_own_val_mae = tot_om / static_cast<double>(tot_oc);
                    }
                }
                j_lin.clear();
                j_lin.shrink_to_fit();

                if (en_cnt > 0) {
                    using DsTableT = std::conditional_t<kRank == 32,
                                                        typename EvalT::DualScreluTable32,
                                                        typename EvalT::DualScreluTable>;
                    auto ds_ptr = std::make_unique<DsTableT>();
                    auto& ds = *ds_ptr;
                    ds.enabled       = 1u;
                    ds.use_exact_mob = use_mob ? 1u : 0u;
                    for (int st = 0; st < n_stages; ++st) ds.stage_enabled[st] = st_en[static_cast<size_t>(st)];

                    auto q_v = [](float x) noexcept -> int8_t {
                        return static_cast<int8_t>(std::clamp<long>(
                            std::lround(static_cast<double>(x) * EvalT::kFmScaleV), -127L, 127L));
                    };
                    for (int ft = 0; ft < kFmTypes; ++ft) {
                        for (int s = 0; s < EvalT::kFmStatesPerType; ++s) {
                            const uint32_t r = c8_off[static_cast<size_t>(ft)] + canon8_compact[static_cast<size_t>(ft)][static_cast<size_t>(s)];
                            for (int f = 0; f < kRank; ++f) ds.v_pat[ft][s][f] = q_v(ds_rows[r].w[f]);
                        }
                    }
                    for (int dp = 0; dp < kSurplusStates; ++dp) {
                        for (int f = 0; f < kRank; ++f) ds.v_surplus[dp][f] = q_v(ds_rows[row_surplus + static_cast<uint32_t>(dp)].w[f]);
                    }
                    for (int m = 0; m < kParityStates; ++m) {
                        for (int f = 0; f < kRank; ++f) ds.v_parity[m][f] = q_v(ds_rows[row_parity + static_cast<uint32_t>(kParityCanon[m])].w[f]);
                    }
                    for (int k = 0; k < kPotMobStates; ++k) {
                        for (int f = 0; f < kRank; ++f) ds.v_potmob[k][f] = q_v(ds_rows[row_potmob + static_cast<uint32_t>(k)].w[f]);
                    }
                    for (int k = 0; k < kEdgeStabStates; ++k) {
                        for (int f = 0; f < kRank; ++f) ds.v_estab[k][f] = q_v(ds_rows[row_estab + static_cast<uint32_t>(k)].w[f]);
                    }
                    if (use_mob) {
                        for (int m = 0; m < EvalT::kMobStates; ++m) {
                            for (int f = 0; f < kRank; ++f) {
                                ds.v_mymob[m][f]  = q_v(ds_rows[row_mymob  + static_cast<uint32_t>(m)].w[f]);
                                ds.v_oppmob[m][f] = q_v(ds_rows[row_oppmob + static_cast<uint32_t>(m)].w[f]);
                            }
                        }
                    }
                    for (int st = 0; st < n_stages; ++st) {
                        auto& sd = ds.stages[st];
                        for (int f = 0; f < kRank; ++f) {
                            sd.w_pos[f] = static_cast<int16_t>(std::clamp<long>(
                                std::lround(static_cast<double>(ds_rows[row_wpos + static_cast<uint32_t>(st)].w[f]) * EvalT::kFmScaleAlpha),
                                -4096L, 4096L));
                            sd.w_neg[f] = static_cast<int16_t>(std::clamp<long>(
                                std::lround(static_cast<double>(ds_rows[row_wneg + static_cast<uint32_t>(st)].w[f]) * EvalT::kFmScaleAlpha),
                                -4096L, 4096L));
                            sd.bias[f]  = static_cast<int16_t>(std::clamp<long>(
                                std::lround(static_cast<double>(ds_rows[row_bias + static_cast<uint32_t>(st)].w[f]) * EvalT::kFmScaleV),
                                -1024L, 1024L));
                        }
                        if (use_mob) {
                            const auto& ms = ds_lin_mob[static_cast<size_t>(st)];
                            auto q_mob = [](float x) noexcept -> int16_t {
                                return static_cast<int16_t>(std::clamp<long>(
                                    std::lround(static_cast<double>(x) * EvalT::kWeightScaleQ3),
                                    -32767L, 32767L));
                            };
                            for (int m = 0; m < EvalT::kMobStates; ++m) {
                                sd.lin_mymob[m]  = q_mob(ms.w[m]);
                                sd.lin_oppmob[m] = q_mob(ms.w[32 + m]);
                            }
                            for (int d = 0; d < EvalT::kMobDiffStates; ++d) {
                                sd.lin_mob_diff[d] = q_mob(ms.w[64 + d]);
                            }
                        }
                    }
                    EvalT::symmetrize_dual_screlu(ds);
                    if constexpr (kRank == 32) {
                        built_ds32 = std::move(ds_ptr);
                        if constexpr (EvalT::kPatternVer == 3) {
                            if (use_pat8) {
                                auto ext_ptr = std::make_unique<typename EvalT::DualScreluPatExt32>();
                                ext_ptr->enabled = 1u;
                                for (int et = 0; et < kExtTypes; ++et) {
                                    for (int s = 0; s < EvalT::kFmStatesPerType; ++s) {
                                        const uint32_t r = ext_off[static_cast<size_t>(et)] + ext_compact[static_cast<size_t>(et)][static_cast<size_t>(s)];
                                        for (int f = 0; f < 32; ++f) {
                                            ext_ptr->v_pat_ext[et][s][f] = q_v(ds_rows[r].w[f]);
                                        }
                                    }
                                }
                                EvalT::symmetrize_dual_screlu_pat_ext(*ext_ptr);
                                built_ds_pat_ext = std::move(ext_ptr);
                            }
                        }
                        if (use_l2) {
                            auto l2_ptr = std::make_unique<typename EvalT::DualScreluL2Head>();
                            l2_ptr->enabled = 1u;
                            for (int st = 0; st < n_stages; ++st) {
                                l2_ptr->stage_enabled[st] = st_en[static_cast<size_t>(st)];
                                if (st_en[static_cast<size_t>(st)] == 0u) continue;
                                const auto& src = ds_l2[static_cast<size_t>(st)];
                                auto& dst = l2_ptr->stages[st];
                                for (int j = 0; j < 16; ++j) {
                                    for (int i = 0; i < 64; ++i) {
                                        dst.w1[j][i] = static_cast<int8_t>(std::clamp<long>(
                                            std::lround(static_cast<double>(src.w1[j][i]) * EvalT::kFmScaleV), -127L, 127L));
                                    }
                                    dst.b1[j] = static_cast<int16_t>(std::clamp<long>(
                                        std::lround(static_cast<double>(src.b1[j]) * EvalT::kFmScaleV), -1024L, 1024L));
                                    dst.w2[j] = static_cast<int16_t>(std::clamp<long>(
                                        std::lround(static_cast<double>(src.w2[j]) * EvalT::kFmScaleAlpha), -4096L, 4096L));
                                }
                            }
                            built_ds_l2 = std::move(l2_ptr);
                        }
                    } else {
                        built_ds = std::move(ds_ptr);
                    }
                    has_built_ds = true;
                }
                };
                if (cfg.ds_rank == 32) run_phase2_ds(std::integral_constant<int, 32>{});
                else                   run_phase2_ds(std::integral_constant<int, 16>{});
            }
        }
        has_built_nl = has_built_fm || has_built_ds;

        // ---------------------------------------------------------------------
        // Phase 1.5 (E22-A, v3 only):
        //   Step A: Per-stage 3-group power-of-2 shift selection (q9995 <= 126/Q)
        //   Step B: Fine-60 D4-canonical single-layer STE QAT
        //           (one-way leaky Clipped-STE + soft range penalty + FP32 anchor + Fake-Quant PairRank)
        // ---------------------------------------------------------------------
        std::vector<std::array<uint8_t, 3>> stage_shifts(static_cast<size_t>(n_stages), {7u, 6u, 6u});
        if constexpr (EvalT::kPatternVer >= 3) {
            if (cfg.qat_stage_shifts || (cfg.enable_qat && cfg.qat_epochs > 0)) {
                if (!lifted_hmap) {
                    lifted_hmap = std::make_unique<HierParentMap>(build_hier_parent_map());
                }
                const HierParentMap& hmap = *lifted_hmap;
                const uint32_t C_c = hmap.C_c;
                std::array<uint32_t, kNumPatterns> qat_pat_canon_off{};
                for (int p = 0; p < kNumPatterns; ++p) {
                    qat_pat_canon_off[static_cast<size_t>(p)] = hmap.type_canon_off[tbl.pats[static_cast<size_t>(p)].type_id];
                }
                std::vector<uint8_t>  canon_tid(C_c, 0u);
                std::vector<int8_t>   canon_grp(C_c, -1);
                std::vector<uint32_t> canon_rep(C_c, 0u);
                {
                    std::vector<uint8_t> seen_rep(C_c, 0u);
                    for (int tid = 0; tid < kNumTypes; ++tid) {
                        const auto& ts = tbl.types[static_cast<size_t>(tid)];
                        const int8_t grp = static_cast<int8_t>(EvalT::v3_group_of_type(tid));
                        for (uint32_t s = 0; s < ts.state_count; ++s) {
                            const uint32_t raw = ts.w_offset + s;
                            const uint32_t cid = hmap.raw_to_canon[raw];
                            if (!seen_rep[cid]) {
                                seen_rep[cid]  = 1u;
                                canon_tid[cid] = static_cast<uint8_t>(tid);
                                canon_grp[cid] = grp;
                                canon_rep[cid] = raw;
                            }
                        }
                    }
                }

                // Step A: Per-stage 3-group shift selection on visited (filtered) training canonical states
                if (cfg.qat_stage_shifts && !train_idx.empty()) {
                    const bool reuse_obs = cfg.use_pcg && (lifted_child_obs_cnt.size() == static_cast<size_t>(n_stages) * C_c);
                    std::vector<std::vector<uint8_t>> visited;
                    if (!reuse_obs) {
                        visited.assign(static_cast<size_t>(n_stages), std::vector<uint8_t>(C_c, 0u));
                        trainer_pool->run([&](int tid) {
                            uint16_t eff[kNumPatterns];
                            for (uint64_t gidx : train_idx) {
                                const Sample32& s = at_merged(gidx);
                                const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                                const int st = stage_of(ply);
                                if (st % n_threads != tid) continue;
                                double td = 0.0, wt = 0.0;
                                if (!filter_and_weight_sample(gidx, s, td, wt)) continue;
                                EvalT::extract_indices(s.P, s.O, eff);
                                auto& vis = visited[static_cast<size_t>(st)];
                                for (int p = 0; p < kNumPatterns; ++p) {
                                    const uint32_t cid = hmap.raw_to_canon[tbl.w_off[static_cast<size_t>(p)] + eff[p]];
                                    vis[cid] = 1u;
                                }
                            }
                        });
                    }
                    trainer_pool->run([&](int tid) {
                        std::vector<float> vals;
                        vals.reserve(C_c / 2u);
                        for (int st = tid; st < n_stages; st += n_threads) {
                            const uint32_t* obs_st = reuse_obs ? (lifted_child_obs_cnt.data() + static_cast<size_t>(st) * C_c) : nullptr;
                            const uint8_t*  vis_st = reuse_obs ? nullptr : visited[static_cast<size_t>(st)].data();
                            const auto& sw  = stages[static_cast<size_t>(st)].w;
                            for (int g = 0; g < 3; ++g) {
                                vals.clear();
                                for (uint32_t cid = 0u; cid < C_c; ++cid) {
                                    const bool is_vis = reuse_obs ? (obs_st[cid] > 0u) : (vis_st[cid] != 0u);
                                    if (is_vis && canon_grp[cid] == g) {
                                        vals.push_back(std::abs(sw[canon_rep[cid]]));
                                    }
                                }
                                if (vals.size() < 16u) continue;
                                std::sort(vals.begin(), vals.end());
                                const size_t q_idx = static_cast<size_t>(
                                    std::floor(0.9995 * static_cast<double>(vals.size() - 1u)));
                                const float q9995 = vals[std::min(q_idx, vals.size() - 1u)];
                                uint8_t best_sh = 7u;
                                for (uint8_t sh = 4u; sh <= 7u; ++sh) {
                                    const float Q = static_cast<float>(EvalT::v3_scale_from_shift(sh));
                                    if (q9995 <= 126.0f / Q) {
                                        best_sh = sh;
                                        break;
                                    }
                                }
                                stage_shifts[static_cast<size_t>(st)][static_cast<size_t>(g)] = best_sh;
                            }
                        }
                    });
                }

                // Step B: Fine-60 D4-canonical single-layer STE QAT (100% 1T==4T byte-deterministic)
                if (cfg.enable_qat && cfg.qat_epochs > 0 && !train_idx.empty()) {
                    auto fake_quant = [](float w, float Q, float lim) noexcept -> float {
                        const float wc = std::clamp(w, -lim, lim);
                        return std::round(wc * Q) / Q;
                    };

                    const bool use_qat_ema = (cfg.qat_ema_decay > 0.0f && cfg.qat_ema_decay < 1.0f);
                    const float ema_beta_main  = cfg.qat_ema_decay;
                    const float ema_beta_small = std::min(cfg.qat_ema_decay, 0.990f);
                    struct QatStage {
                        std::vector<float>    w_canon;
                        std::vector<float>    w_ema;
                        std::vector<float>    w_init;
                        std::vector<float>    w_fq;
                        std::vector<float>    w_m;
                        std::vector<float>    w_v;
                        std::vector<uint32_t> w_step;
                        std::array<float, kSurplusStates>  surplus{}, surplus_ema{}, surplus_init{}, surplus_fq{}, surplus_m{}, surplus_v{};
                        std::array<uint32_t, kSurplusStates> surplus_step{};
                        std::array<float, kParityStates>   parity{},  parity_ema{},  parity_init{},  parity_fq{},  parity_m{},  parity_v{};
                        std::array<uint32_t, kParityStates> parity_step{};
                        std::array<float, kPotMobStates>   potmob{},  potmob_ema{},  potmob_init{},  potmob_fq{},  potmob_m{},  potmob_v{};
                        std::array<uint32_t, kPotMobStates> potmob_step{};
                        std::array<float, kEdgeStabStates> estab{},   estab_ema{},   estab_init{},   estab_fq{},   estab_m{},   estab_v{};
                        std::array<uint32_t, kEdgeStabStates> estab_step{};
                        float    bias = 0.0f, bias_ema = 0.0f, bias_init = 0.0f, bias_fq = 0.0f, bias_m = 0.0f, bias_v = 0.0f;
                        uint32_t bias_step = 0u;
                        float    Q_grp[3]{8.0f, 16.0f, 16.0f};
                        float    lim_grp[3]{127.0f / 8.0f, 127.0f / 16.0f, 127.0f / 16.0f};
                    };

                    std::vector<QatStage> qst(static_cast<size_t>(n_stages));
                    trainer_pool->run([&](int tid) {
                        for (int st = tid; st < n_stages; st += n_threads) {
                            auto& qs = qst[static_cast<size_t>(st)];
                            const auto& src = stages[static_cast<size_t>(st)];
                            for (int g = 0; g < 3; ++g) {
                                const float Q = static_cast<float>(EvalT::v3_scale_from_shift(
                                    stage_shifts[static_cast<size_t>(st)][static_cast<size_t>(g)]));
                                qs.Q_grp[g]   = Q;
                                qs.lim_grp[g] = 127.0f / Q;
                            }
                            qs.w_canon.resize(C_c);
                            qs.w_init.resize(C_c);
                            qs.w_fq.resize(C_c);
                            qs.w_m.assign(C_c, 0.0f);
                            qs.w_v.assign(C_c, 0.0f);
                            qs.w_step.assign(C_c, 0u);
                            for (uint32_t cid = 0u; cid < C_c; ++cid) {
                                const float w0 = src.w[canon_rep[cid]];
                                qs.w_canon[cid] = w0;
                                const int8_t g = canon_grp[cid];
                                const float Q   = (g < 0) ? 1024.0f : qs.Q_grp[g];
                                const float lim = (g < 0) ? 31.5f   : qs.lim_grp[g];
                                qs.w_init[cid] = std::clamp(w0, -lim, lim);
                                qs.w_fq[cid]   = fake_quant(w0, Q, lim);
                            }
                            for (int i = 0; i < kSurplusStates; ++i) {
                                const float v = src.surplus[static_cast<size_t>(i)];
                                qs.surplus[static_cast<size_t>(i)]      = v;
                                qs.surplus_init[static_cast<size_t>(i)] = std::clamp(v, -31.5f, 31.5f);
                                qs.surplus_fq[static_cast<size_t>(i)]   = fake_quant(v, 1024.0f, 31.5f);
                            }
                            for (int i = 0; i < kParityStates; ++i) {
                                const float v = src.parity[static_cast<size_t>(kParityCanon[static_cast<size_t>(i)])];
                                qs.parity[static_cast<size_t>(i)]      = v;
                                qs.parity_init[static_cast<size_t>(i)] = std::clamp(v, -31.5f, 31.5f);
                                qs.parity_fq[static_cast<size_t>(i)]   = fake_quant(v, 1024.0f, 31.5f);
                            }
                            for (int i = 0; i < kPotMobStates; ++i) {
                                const float v = src.potmob[static_cast<size_t>(i)];
                                qs.potmob[static_cast<size_t>(i)]      = v;
                                qs.potmob_init[static_cast<size_t>(i)] = std::clamp(v, -31.5f, 31.5f);
                                qs.potmob_fq[static_cast<size_t>(i)]   = fake_quant(v, 1024.0f, 31.5f);
                            }
                            for (int i = 0; i < kEdgeStabStates; ++i) {
                                const float v = src.estab[static_cast<size_t>(i)];
                                qs.estab[static_cast<size_t>(i)]      = v;
                                qs.estab_init[static_cast<size_t>(i)] = std::clamp(v, -31.5f, 31.5f);
                                qs.estab_fq[static_cast<size_t>(i)]   = fake_quant(v, 1024.0f, 31.5f);
                            }
                            qs.bias      = src.bias;
                            qs.bias_init = src.bias;
                            qs.bias_fq   = std::round(src.bias * 1024.0f) / 1024.0f;
                            if (use_qat_ema) {
                                qs.w_ema       = qs.w_canon;
                                qs.surplus_ema = qs.surplus;
                                qs.parity_ema  = qs.parity;
                                qs.potmob_ema  = qs.potmob;
                                qs.estab_ema   = qs.estab;
                                qs.bias_ema    = qs.bias;
                            }
                        }
                    });

                    auto forward_qat = [&](int st_id, const uint16_t eff[kNumPatterns],
                                           int dp, uint8_t par_i, uint8_t pot_i, uint8_t est_i,
                                           uint8_t my_mob = 0u, uint8_t opp_mob = 0u) noexcept -> float {
                        const auto& qs = qst[static_cast<size_t>(st_id)];
                        float sum = qs.bias_fq
                                  + qs.surplus_fq[static_cast<size_t>(dp)]
                                  + qs.parity_fq[static_cast<size_t>(par_i)]
                                  + qs.potmob_fq[static_cast<size_t>(pot_i)]
                                  + qs.estab_fq[static_cast<size_t>(est_i)];
                        const float* wfq = qs.w_fq.data();
                        for (int p = 0; p < kNumPatterns; ++p) {
                            const uint32_t cid = hmap.raw_to_canon[tbl.w_off[static_cast<size_t>(p)] + eff[p]];
                            sum += wfq[cid];
                        }
                        if constexpr (EvalT::kPatternVer >= 3) {
                            if (has_built_nl) {
                                sum += static_cast<float>(eval_built_fm_q3(
                                    st_id, eff, static_cast<uint8_t>(dp), par_i, pot_i, est_i, my_mob, opp_mob)) * (1.0f / 1024.0f);
                            }
                        } else {
                            (void)my_mob; (void)opp_mob;
                        }
                        return sum;
                    };

                    struct QatGradRec {
                        uint8_t  st;
                        uint8_t  kind; // 0:w_canon, 1:surplus, 2:parity, 3:potmob, 4:estab, 5:bias
                        uint32_t idx;
                        float    g;
                    };
                    std::vector<std::vector<std::vector<QatGradRec>>> t_qgrads(
                        static_cast<size_t>(n_threads),
                        std::vector<std::vector<QatGradRec>>(static_cast<size_t>(n_stages)));
                    std::vector<std::vector<std::vector<QatGradRec>>> t_qpair_grads(
                        static_cast<size_t>(n_threads),
                        std::vector<std::vector<QatGradRec>>(static_cast<size_t>(n_stages)));

                    struct QatThreadScratch {
                        std::vector<float>    w_sum;
                        std::vector<uint32_t> w_cnt;
                        std::vector<float>    w_pair_sum;
                        std::vector<uint32_t> w_pair_cnt;
                        std::vector<uint32_t> touched;
                        explicit QatThreadScratch(uint32_t n)
                            : w_sum(n, 0.0f), w_cnt(n, 0u), w_pair_sum(n, 0.0f), w_pair_cnt(n, 0u) {
                            touched.reserve(16384u);
                        }
                    };
                    const bool use_qat_jitter = (cfg.qat_jitter_weight > 0.0f);
                    const uint64_t jit_stride = static_cast<uint64_t>(std::clamp(cfg.qat_jitter_stride, 1, 64));
                    auto eval_board_qat = [&](uint64_t bP, uint64_t bO, int bply) noexcept -> float {
                        const int cp = std::clamp(bply, 0, EvalT::kNumPlies - 1);
                        const int cst = stage_of(cp);
                        const int cdp = std::clamp(bb::popcount(bP), 0, kSurplusStates - 1);
                        const uint8_t cpar = kParityCanon[EvalT::quad_parity_mask(bP, bO)];
                        const uint8_t cpot = EvalT::potmob_diff_idx(bP, bO);
                        const uint8_t cest = EvalT::edge_stab_diff_idx(bP, bO);
                        uint16_t ceff[kNumPatterns];
                        EvalT::extract_indices(bP, bO, ceff);
                        uint8_t cmm = 0u, com = 0u;
                        if constexpr (EvalT::kPatternVer >= 3) {
                            if (ds_uses_exact_mob()) {
                                cmm = EvalT::mob_idx(bb::get_moves(bP, bO));
                                com = EvalT::mob_idx(bb::get_moves(bO, bP));
                            }
                        }
                        return forward_qat(cst, ceff, cdp, cpar, cpot, cest, cmm, com);
                    };
                    std::vector<QatThreadScratch> t_scratch;
                    t_scratch.reserve(static_cast<size_t>(n_threads));
                    for (int t = 0; t < n_threads; ++t) t_scratch.emplace_back(C_c);

                    auto forward_qat_canon = [&](int st_id, const uint16_t local_canon[kNumPatterns],
                                                 int dp, uint8_t par_i, uint8_t pot_i, uint8_t est_i) noexcept -> float {
                        const auto& qs = qst[static_cast<size_t>(st_id)];
                        float sum = qs.bias_fq
                                  + qs.surplus_fq[static_cast<size_t>(dp)]
                                  + qs.parity_fq[static_cast<size_t>(par_i)]
                                  + qs.potmob_fq[static_cast<size_t>(pot_i)]
                                  + qs.estab_fq[static_cast<size_t>(est_i)];
                        const float* wfq = qs.w_fq.data();
                        for (int p = 0; p < kNumPatterns; ++p) {
                            sum += wfq[qat_pat_canon_off[static_cast<size_t>(p)] + local_canon[p]];
                        }
                        if constexpr (EvalT::kPatternVer >= 3) {
                            if (has_built_fm) {
                                uint16_t fm_eff[kNumPatterns]{};
                                auto set_eff = [&](int p) noexcept {
                                    fm_eff[p] = static_cast<uint16_t>(
                                        canon_rep[qat_pat_canon_off[static_cast<size_t>(p)] + local_canon[p]] - tbl.w_off[static_cast<size_t>(p)]);
                                };
                                for (int p : EvalT::kFmPatIdx) set_eff(p);
                                sum += static_cast<float>(eval_built_fm_q3(
                                    st_id, fm_eff, static_cast<uint8_t>(dp), par_i, pot_i, est_i)) * (1.0f / 1024.0f);
                            }
                        }
                        return sum;
                    };

                    const bool use_compact_qat = cfg.use_pcg && !lifted_samples.empty() && !has_built_ds && !use_qat_jitter;
                    const bool use_compact_qpair = cfg.use_pcg && !cfg.use_rcr_pair && !lifted_pairs.empty() && (cfg.pcg_pair_weight > 0.0f) && !has_built_ds;
                    std::vector<uint32_t> q_sorder, q_srec, q_sold;
                    if (use_compact_qat) {
                        q_sorder.resize(lifted_samples.size());
                        for (size_t i = 0; i < lifted_samples.size(); ++i) {
                            q_sorder[i] = static_cast<uint32_t>(i);
                            if (cfg.recent_ratio > 0.0f) {
                                if ((lifted_samples[i].is_endgame & 2u) != 0u) q_srec.push_back(static_cast<uint32_t>(i));
                                else                                           q_sold.push_back(static_cast<uint32_t>(i));
                            }
                        }
                    }
                    std::vector<uint32_t> q_cporder;
                    if (use_compact_qpair) {
                        q_cporder.resize(lifted_pairs.size());
                        for (size_t i = 0; i < lifted_pairs.size(); ++i) q_cporder[i] = static_cast<uint32_t>(i);
                    }
                    std::vector<uint64_t> q_porder;
                    if (!use_compact_qpair) q_porder = train_pairs;
                    size_t q_pair_cursor = 0u;
                    const size_t q_ep_n = use_compact_qat ? lifted_samples.size() : train_idx.size();
                    const size_t q_batches_per_ep = (q_ep_n + step_sz - 1u) / step_sz;
                    const size_t q_total_batches = std::max<size_t>(1u, static_cast<size_t>(cfg.qat_epochs) * q_batches_per_ep);
                    size_t q_global_batch = 0u;
                    const float q_pair_ratio = (cfg.pcg_pair_weight > 0.0f) ? (cfg.qat_pair_weight / cfg.pcg_pair_weight) : 0.0f;

                    for (int ep = 0; ep < cfg.qat_epochs; ++ep) {
                        if (use_compact_qat) {
                            if (cfg.recent_ratio > 0.0f && !q_srec.empty() && !q_sold.empty()) {
                                std::shuffle(q_srec.begin(), q_srec.end(), rng_);
                                std::shuffle(q_sold.begin(), q_sold.end(), rng_);
                                const size_t tot = lifted_samples.size();
                                const size_t n_rec = std::clamp<size_t>(
                                    static_cast<size_t>(std::llround(static_cast<double>(cfg.recent_ratio) * static_cast<double>(tot))),
                                    1u, tot - 1u);
                                const size_t n_old = tot - n_rec;
                                q_sorder.resize(tot);
                                for (size_t k = 0; k < n_rec; ++k) q_sorder[k] = q_srec[k % q_srec.size()];
                                for (size_t k = 0; k < n_old; ++k) q_sorder[n_rec + k] = q_sold[k % q_sold.size()];
                                std::shuffle(q_sorder.begin(), q_sorder.end(), rng_);
                            } else {
                                std::shuffle(q_sorder.begin(), q_sorder.end(), rng_);
                            }
                        } else {
                            build_epoch_order(order);
                        }
                        if (use_compact_qpair) {
                            std::shuffle(q_cporder.begin(), q_cporder.end(), rng_);
                        } else if (!q_porder.empty()) {
                            std::shuffle(q_porder.begin(), q_porder.end(), rng_);
                        }
                        q_pair_cursor = 0u;

                        const size_t q_ord_sz = use_compact_qat ? q_sorder.size() : order.size();
                        for (size_t b0 = 0; b0 < q_ord_sz; b0 += step_sz) {
                            const size_t b1 = std::min(q_ord_sz, b0 + step_sz);
                            const size_t bn = b1 - b0;
                            const double prog = (q_total_batches > 1u)
                                ? (static_cast<double>(q_global_batch) / static_cast<double>(q_total_batches - 1u))
                                : 0.0;
                            const float cos_f = static_cast<float>(0.5 * (1.0 + std::cos(3.14159265358979323846 * prog)));
                            const float lr = cfg.qat_lr_end + (cfg.qat_lr_start - cfg.qat_lr_end) * cos_f;
                            // Phase E38: Nagel ICML 2022 bin-center oscillation dampening ramp (0.35 -> 1.0)
                            const float damp_lam = (cfg.qat_dampen > 0.0f && prog > 0.35)
                                ? (cfg.qat_dampen * static_cast<float>((prog - 0.35) / 0.65))
                                : 0.0f;
                            ++q_global_batch;

                            const size_t q_psz = use_compact_qpair ? q_cporder.size() : q_porder.size();
                            const size_t n_pr = (cfg.qat_pair_weight > 0.0f && q_psz > 0u)
                                ? std::min<size_t>(512u, q_psz) : 0u;
                            const size_t batch_pair_cursor = q_pair_cursor;

                            // Phase A: Fake-Quantized Forward + Sample & PairRank Gradients
                            trainer_pool->run([&](int tid) {
                                auto& by_st  = t_qgrads[static_cast<size_t>(tid)];
                                auto& pby_st = t_qpair_grads[static_cast<size_t>(tid)];
                                for (int st = 0; st < n_stages; ++st) {
                                    by_st[static_cast<size_t>(st)].clear();
                                    pby_st[static_cast<size_t>(st)].clear();
                                }

                                const size_t s0 = b0 + (bn * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                                const size_t s1 = b0 + (bn * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                                if (use_compact_qat) {
                                    for (size_t i = s0; i < s1; ++i) {
                                        const auto& cs = lifted_samples[q_sorder[i]];
                                        const int st_id = static_cast<int>(cs.stage);
                                        const int dp = std::clamp<int>(static_cast<int>(cs.disc_p), 0, kSurplusStates - 1);
                                        const float pred = forward_qat_canon(st_id, cs.local_canon, dp,
                                                                             cs.parity_idx, cs.potmob_idx, cs.estab_idx);
                                        const float g_val = cs.base_weight * loss_grad_scalar(st_id, pred, cs.target);
                                        auto& out = by_st[static_cast<size_t>(st_id)];
                                        const uint8_t st8 = cs.stage;
                                        out.push_back(QatGradRec{st8, 5u, 0u, g_val});
                                        out.push_back(QatGradRec{st8, 1u, static_cast<uint32_t>(dp), g_val});
                                        out.push_back(QatGradRec{st8, 2u, static_cast<uint32_t>(cs.parity_idx), g_val});
                                        out.push_back(QatGradRec{st8, 3u, static_cast<uint32_t>(cs.potmob_idx), g_val});
                                        out.push_back(QatGradRec{st8, 4u, static_cast<uint32_t>(cs.estab_idx), g_val});
                                        for (int p = 0; p < kNumPatterns; ++p) {
                                            const uint32_t cid = qat_pat_canon_off[static_cast<size_t>(p)] + cs.local_canon[p];
                                            out.push_back(QatGradRec{st8, 0u, cid, g_val});
                                        }
                                    }
                                } else {
                                    uint16_t eff[kNumPatterns];
                                    for (size_t i = s0; i < s1; ++i) {
                                        const uint64_t gidx = order[i];
                                        const Sample32& s = at_merged(gidx);
                                        double target_d = 0.0, wt_d = 0.0;
                                        if (!filter_and_weight_sample(gidx, s, target_d, wt_d)) continue;
                                        const float wt = static_cast<float>(wt_d);
                                        const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                                        const int st_id = stage_of(ply);
                                        const int dp = std::clamp(bb::popcount(s.P), 0, kSurplusStates - 1);
                                        const uint8_t par_i = kParityCanon[EvalT::quad_parity_mask(s.P, s.O)];
                                        const uint8_t pot_i = EvalT::potmob_diff_idx(s.P, s.O);
                                        const uint8_t est_i = EvalT::edge_stab_diff_idx(s.P, s.O);
                                        EvalT::extract_indices(s.P, s.O, eff);
                                        uint8_t qmm = 0u, qom = 0u;
                                        if constexpr (EvalT::kPatternVer >= 3) {
                                            if (ds_uses_exact_mob()) {
                                                qmm = EvalT::mob_idx(bb::get_moves(s.P, s.O));
                                                qom = EvalT::mob_idx(bb::get_moves(s.O, s.P));
                                            }
                                        }
                                        const float pred = forward_qat(st_id, eff, dp, par_i, pot_i, est_i, qmm, qom);
                                        const float target_f = static_cast<float>(target_d);
                                        const int bk = sample_ts_bound_kind(s);
                                        if ((bk == 1 && pred >= target_f) || (bk == -1 && pred <= target_f)) continue;
                                        float g_val = wt * loss_grad_scalar(st_id, pred, target_f);
                                        if (use_qat_jitter && bk == 0 && ply >= 12 && ply <= 41 &&
                                            (gidx % jit_stride) == 0ULL) {
                                            uint64_t mv = bb::get_moves(s.P, s.O);
                                            if (mv != 0ULL) {
                                                const int cply = std::min(ply + 1, EvalT::kNumPlies - 1);
                                                float v_1ply = -1e9f;
                                                while (mv) {
                                                    const int sq = bb::ctz(mv);
                                                    mv &= (mv - 1ULL);
                                                    const uint64_t fl = bb::calc_flip_unchecked(s.P, s.O, sq);
                                                    const uint64_t cP = s.O ^ fl;
                                                    const uint64_t cO = s.P ^ fl ^ (1ULL << sq);
                                                    float child_v = 0.0f;
                                                    if (cP == 0ULL) {
                                                        child_v = -64.0f;
                                                    } else if (bb::get_moves(cP, cO) == 0ULL) {
                                                        if (bb::get_moves(cO, cP) == 0ULL) {
                                                            child_v = static_cast<float>(final_disc_diff(cP, cO));
                                                        } else {
                                                            child_v = -eval_board_qat(cO, cP, cply);
                                                        }
                                                    } else {
                                                        child_v = eval_board_qat(cP, cO, cply);
                                                    }
                                                    const float sc = -child_v;
                                                    if (sc > v_1ply) v_1ply = sc;
                                                }
                                                const float jdiff = pred - std::clamp(v_1ply, -64.0f, 64.0f);
                                                g_val += wt * cfg.qat_jitter_weight * std::clamp(jdiff, -2.0f, 2.0f);
                                            }
                                        }
                                        auto& out = by_st[static_cast<size_t>(st_id)];
                                        const uint8_t st8 = static_cast<uint8_t>(st_id);
                                        out.push_back(QatGradRec{st8, 5u, 0u, g_val});
                                        out.push_back(QatGradRec{st8, 1u, static_cast<uint32_t>(dp), g_val});
                                        out.push_back(QatGradRec{st8, 2u, static_cast<uint32_t>(par_i), g_val});
                                        out.push_back(QatGradRec{st8, 3u, static_cast<uint32_t>(pot_i), g_val});
                                        out.push_back(QatGradRec{st8, 4u, static_cast<uint32_t>(est_i), g_val});
                                        for (int p = 0; p < kNumPatterns; ++p) {
                                            const uint32_t cid = hmap.raw_to_canon[tbl.w_off[static_cast<size_t>(p)] + eff[p]];
                                            out.push_back(QatGradRec{st8, 0u, cid, g_val});
                                        }
                                    }
                                }

                                if (n_pr > 0u) {
                                    const size_t pk0 = (n_pr * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                                    const size_t pk1 = (n_pr * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                                    if (use_compact_qpair) {
                                        for (size_t k = pk0; k < pk1; ++k) {
                                            const auto& cp = lifted_pairs[q_cporder[(batch_pair_cursor + k) % q_psz]];
                                            const int st_id = static_cast<int>(cp.stage);
                                            const int dp1 = std::clamp<int>(static_cast<int>(cp.dp[0]), 0, kSurplusStates - 1);
                                            const int dp2 = std::clamp<int>(static_cast<int>(cp.dp[1]), 0, kSurplusStates - 1);
                                            const float p1 = forward_qat_canon(st_id, cp.local_canon[0], dp1, cp.par[0], cp.pot[0], cp.est[0]);
                                            const float p2 = forward_qat_canon(st_id, cp.local_canon[1], dp2, cp.par[1], cp.pot[1], cp.est[1]);
                                            const float sg1 = static_cast<float>(cp.sgn[0]);
                                            const float sg2 = static_cast<float>(cp.sgn[1]);
                                            const float pw  = cp.weight * q_pair_ratio;
                                            float gp1 = 0.0f, gp2 = 0.0f;
                                            if (cfg.pcg_pair_bounded) {
                                                const float margin = sg1 * p1 - sg2 * p2;
                                                float ploss = 0.0f, pg = 0.0f, ph = 0.0f;
                                                eval_bounded_pair_loss(margin, cp.dy_target, pw,
                                                                       cfg.pcg_pair_delta, cfg.pcg_pair_over_eps,
                                                                       ploss, pg, ph);
                                                gp1 =  pg * sg1;
                                                gp2 = -pg * sg2;
                                            } else {
                                                const float margin = (sg1 * p1 - sg2 * p2) * 0.5f;
                                                const float prob_err = 1.0f / (1.0f + std::exp(std::clamp(margin, -12.0f, 12.0f)));
                                                gp1 = -0.5f * pw * sg1 * prob_err;
                                                gp2 =  0.5f * pw * sg2 * prob_err;
                                            }
                                            auto& pout = pby_st[static_cast<size_t>(st_id)];
                                            const uint8_t st8 = cp.stage;
                                            if (cp.sgn[0] != cp.sgn[1]) {
                                                pout.push_back(QatGradRec{st8, 5u, 0u, gp1 + gp2});
                                            }
                                            if (dp1 != dp2) {
                                                pout.push_back(QatGradRec{st8, 1u, static_cast<uint32_t>(dp1), gp1});
                                                pout.push_back(QatGradRec{st8, 1u, static_cast<uint32_t>(dp2), gp2});
                                            } else if (cp.sgn[0] != cp.sgn[1]) {
                                                pout.push_back(QatGradRec{st8, 1u, static_cast<uint32_t>(dp1), gp1 + gp2});
                                            }
                                            if (cp.par[0] != cp.par[1]) {
                                                pout.push_back(QatGradRec{st8, 2u, static_cast<uint32_t>(cp.par[0]), gp1});
                                                pout.push_back(QatGradRec{st8, 2u, static_cast<uint32_t>(cp.par[1]), gp2});
                                            } else if (cp.sgn[0] != cp.sgn[1]) {
                                                pout.push_back(QatGradRec{st8, 2u, static_cast<uint32_t>(cp.par[0]), gp1 + gp2});
                                            }
                                            if (cp.pot[0] != cp.pot[1]) {
                                                pout.push_back(QatGradRec{st8, 3u, static_cast<uint32_t>(cp.pot[0]), gp1});
                                                pout.push_back(QatGradRec{st8, 3u, static_cast<uint32_t>(cp.pot[1]), gp2});
                                            } else if (cp.sgn[0] != cp.sgn[1]) {
                                                pout.push_back(QatGradRec{st8, 3u, static_cast<uint32_t>(cp.pot[0]), gp1 + gp2});
                                            }
                                            if (cp.est[0] != cp.est[1]) {
                                                pout.push_back(QatGradRec{st8, 4u, static_cast<uint32_t>(cp.est[0]), gp1});
                                                pout.push_back(QatGradRec{st8, 4u, static_cast<uint32_t>(cp.est[1]), gp2});
                                            } else if (cp.sgn[0] != cp.sgn[1]) {
                                                pout.push_back(QatGradRec{st8, 4u, static_cast<uint32_t>(cp.est[0]), gp1 + gp2});
                                            }
                                            for (int p = 0; p < kNumPatterns; ++p) {
                                                const uint32_t c1 = qat_pat_canon_off[static_cast<size_t>(p)] + cp.local_canon[0][p];
                                                const uint32_t c2 = qat_pat_canon_off[static_cast<size_t>(p)] + cp.local_canon[1][p];
                                                if (c1 != c2) {
                                                    pout.push_back(QatGradRec{st8, 0u, c1, gp1});
                                                    pout.push_back(QatGradRec{st8, 0u, c2, gp2});
                                                } else if (cp.sgn[0] != cp.sgn[1]) {
                                                    pout.push_back(QatGradRec{st8, 0u, c1, gp1 + gp2});
                                                }
                                            }
                                        }
                                    } else {
                                        uint16_t e1[kNumPatterns], e2[kNumPatterns];
                                        for (size_t k = pk0; k < pk1; ++k) {
                                            const uint64_t idx = q_porder[(batch_pair_cursor + k) % q_psz];
                                            const bool is_old = (cfg.tail_window > 0ULL && idx < N1 && idx < tail_start);
                                            if (is_old && cfg.old_weight <= 0.0f) continue;
                                            const Sample32& s1 = at_merged(idx);
                                            const Sample32& s2 = at_merged(idx + 1ULL);
                                            const int ply = std::clamp<int>(static_cast<int>(s1.ply), 0, EvalT::kNumPlies - 1);
                                            const int st_id = stage_of(ply);
                                            const int dp1 = std::clamp(bb::popcount(s1.P), 0, kSurplusStates - 1);
                                            const int dp2 = std::clamp(bb::popcount(s2.P), 0, kSurplusStates - 1);
                                            const uint8_t pa1 = kParityCanon[EvalT::quad_parity_mask(s1.P, s1.O)];
                                            const uint8_t po1 = EvalT::potmob_diff_idx(s1.P, s1.O);
                                            const uint8_t es1 = EvalT::edge_stab_diff_idx(s1.P, s1.O);
                                            const uint8_t pa2 = kParityCanon[EvalT::quad_parity_mask(s2.P, s2.O)];
                                            const uint8_t po2 = EvalT::potmob_diff_idx(s2.P, s2.O);
                                            const uint8_t es2 = EvalT::edge_stab_diff_idx(s2.P, s2.O);
                                            EvalT::extract_indices(s1.P, s1.O, e1);
                                            EvalT::extract_indices(s2.P, s2.O, e2);
                                            uint8_t mm1 = 0u, om1 = 0u, mm2 = 0u, om2 = 0u;
                                            if constexpr (EvalT::kPatternVer >= 3) {
                                                if (ds_uses_exact_mob()) {
                                                    mm1 = EvalT::mob_idx(bb::get_moves(s1.P, s1.O));
                                                    om1 = EvalT::mob_idx(bb::get_moves(s1.O, s1.P));
                                                    mm2 = EvalT::mob_idx(bb::get_moves(s2.P, s2.O));
                                                    om2 = EvalT::mob_idx(bb::get_moves(s2.O, s2.P));
                                                }
                                            }
                                            const float p1 = forward_qat(st_id, e1, dp1, pa1, po1, es1, mm1, om1);
                                            const float p2 = forward_qat(st_id, e2, dp2, pa2, po2, es2, mm2, om2);
                                            const float sg1 = ((s1.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0f : 1.0f;
                                            const float sg2 = ((s2.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0f : 1.0f;
                                            const float y_sign = (s1.root_q_q8 > s2.root_q_q8) ? 1.0f : -1.0f;
                                            float pw = cfg.qat_pair_weight * ((ply >= 24 && ply <= 44) ? 1.5f : 1.0f);
                                            if (is_extra_idx(idx))       pw *= cfg.extra_weight;
                                            else if (is_extra2_idx(idx)) pw *= cfg.extra2_weight;
                                            else if (is_extra3_idx(idx)) pw *= cfg.extra3_weight;
                                            else if (is_extra4_idx(idx)) pw *= cfg.extra4_weight;
                                            else if (is_dag_idx(idx))    pw *= cfg.dag_weight;
                                            if (is_old)                  pw *= cfg.old_weight;
                                            if (pw <= 0.0f) continue;
                                            float gp1 = 0.0f, gp2 = 0.0f;
                                            if (cfg.use_rcr_pair) {
                                                const float tau = static_cast<float>(
                                                    detail::band_schedule(mid22_of(st_id) >> 1).wdl_tau);
                                                const float u1 = sg1 * p1;
                                                const float u2 = sg2 * p2;
                                                const float y1 = static_cast<float>(q8_to_discs(s1.root_q_q8));
                                                const float y2 = static_cast<float>(q8_to_discs(s2.root_q_q8));
                                                float gu1 = 0.0f, gu2 = 0.0f;
                                                eval_rcr_pair_grad(u1, u2, y1, y2, tau, pw, gu1, gu2);
                                                gp1 = gu1 * sg1;
                                                gp2 = gu2 * sg2;
                                            } else if (cfg.pcg_pair_bounded) {
                                                const float dy_target = std::clamp(
                                                    std::abs(static_cast<float>(s1.root_q_q8 - s2.root_q_q8)) / 256.0f,
                                                    1.0f, 6.0f);
                                                const float margin = y_sign * (sg1 * p1 - sg2 * p2);
                                                float ploss = 0.0f, pg = 0.0f, ph = 0.0f;
                                                eval_bounded_pair_loss(margin, dy_target, pw,
                                                                       cfg.pcg_pair_delta, cfg.pcg_pair_over_eps,
                                                                       ploss, pg, ph);
                                                gp1 =  pg * y_sign * sg1;
                                                gp2 = -pg * y_sign * sg2;
                                            } else {
                                                const float margin = y_sign * (sg1 * p1 - sg2 * p2) * 0.5f;
                                                const float prob_err = 1.0f / (1.0f + std::exp(std::clamp(margin, -12.0f, 12.0f)));
                                                gp1 = -0.5f * pw * y_sign * sg1 * prob_err;
                                                gp2 =  0.5f * pw * y_sign * sg2 * prob_err;
                                            }
                                            auto& pout = pby_st[static_cast<size_t>(st_id)];
                                            const uint8_t st8 = static_cast<uint8_t>(st_id);
                                            const bool same_cancels = (!cfg.use_rcr_pair && sg1 == sg2);
                                            if (!same_cancels) {
                                                pout.push_back(QatGradRec{st8, 5u, 0u, gp1 + gp2});
                                            }
                                            if (dp1 != dp2) {
                                                pout.push_back(QatGradRec{st8, 1u, static_cast<uint32_t>(dp1), gp1});
                                                pout.push_back(QatGradRec{st8, 1u, static_cast<uint32_t>(dp2), gp2});
                                            } else if (!same_cancels) {
                                                pout.push_back(QatGradRec{st8, 1u, static_cast<uint32_t>(dp1), gp1 + gp2});
                                            }
                                            if (pa1 != pa2) {
                                                pout.push_back(QatGradRec{st8, 2u, static_cast<uint32_t>(pa1), gp1});
                                                pout.push_back(QatGradRec{st8, 2u, static_cast<uint32_t>(pa2), gp2});
                                            } else if (!same_cancels) {
                                                pout.push_back(QatGradRec{st8, 2u, static_cast<uint32_t>(pa1), gp1 + gp2});
                                            }
                                            if (po1 != po2) {
                                                pout.push_back(QatGradRec{st8, 3u, static_cast<uint32_t>(po1), gp1});
                                                pout.push_back(QatGradRec{st8, 3u, static_cast<uint32_t>(po2), gp2});
                                            } else if (!same_cancels) {
                                                pout.push_back(QatGradRec{st8, 3u, static_cast<uint32_t>(po1), gp1 + gp2});
                                            }
                                            if (es1 != es2) {
                                                pout.push_back(QatGradRec{st8, 4u, static_cast<uint32_t>(es1), gp1});
                                                pout.push_back(QatGradRec{st8, 4u, static_cast<uint32_t>(es2), gp2});
                                            } else if (!same_cancels) {
                                                pout.push_back(QatGradRec{st8, 4u, static_cast<uint32_t>(es1), gp1 + gp2});
                                            }
                                            for (int p = 0; p < kNumPatterns; ++p) {
                                                const uint32_t c1 = hmap.raw_to_canon[tbl.w_off[static_cast<size_t>(p)] + e1[p]];
                                                const uint32_t c2 = hmap.raw_to_canon[tbl.w_off[static_cast<size_t>(p)] + e2[p]];
                                                if (c1 != c2) {
                                                    pout.push_back(QatGradRec{st8, 0u, c1, gp1});
                                                    pout.push_back(QatGradRec{st8, 0u, c2, gp2});
                                                } else if (!same_cancels) {
                                                    pout.push_back(QatGradRec{st8, 0u, c1, gp1 + gp2});
                                                }
                                            }
                                        }
                                    }
                                }
                            });

                            // Phase B: Per-stage deterministic accumulation + One-way leaky Clipped-STE AdamW
                            trainer_pool->run([&](int tid) {
                                auto& sc = t_scratch[static_cast<size_t>(tid)];
                                auto apply_ste_update = [&](float& w, float w_init, float& w_fq,
                                                            float& m, float& v, uint32_t& step,
                                                            float g_avg, float Q, float lim,
                                                            float* w_ema_ptr, float ema_beta) noexcept {
                                    if (std::abs(w) > lim && (w * g_avg) < 0.0f) {
                                        g_avg = 0.0f;
                                    }
                                    if (cfg.qat_sat_penalty > 0.0f) {
                                        const float soft_lim = 0.92f * lim;
                                        const float aw = std::abs(w);
                                        if (aw > soft_lim) {
                                            const float sgn = (w >= 0.0f) ? 1.0f : -1.0f;
                                            g_avg += cfg.qat_sat_penalty * sgn * (aw - soft_lim);
                                        }
                                    }
                                    if (cfg.qat_anchor_reg > 0.0f) {
                                        g_avg += cfg.qat_anchor_reg * (w - w_init);
                                    }
                                    if (damp_lam > 0.0f && std::abs(w) <= lim) {
                                        g_avg += 2.0f * damp_lam * (w - w_fq);
                                    }
                                    adamw_update(w, m, v, step, g_avg, lr, 0.0f, lim * 1.05f);
                                    w_fq = fake_quant(w, Q, lim);
                                    if (w_ema_ptr != nullptr) {
                                        *w_ema_ptr = ema_beta * (*w_ema_ptr) + (1.0f - ema_beta) * w;
                                    }
                                };

                                for (int st = tid; st < n_stages; st += n_threads) {
                                    auto& qs = qst[static_cast<size_t>(st)];
                                    sc.touched.clear();
                                    float surp_g[kSurplusStates]{};   uint32_t surp_c[kSurplusStates]{};
                                    float surp_pg[kSurplusStates]{};  uint32_t surp_pc[kSurplusStates]{};
                                    float par_g[kParityStates]{};     uint32_t par_c[kParityStates]{};
                                    float par_pg[kParityStates]{};    uint32_t par_pc[kParityStates]{};
                                    float pot_g[kPotMobStates]{};     uint32_t pot_c[kPotMobStates]{};
                                    float pot_pg[kPotMobStates]{};    uint32_t pot_pc[kPotMobStates]{};
                                    float est_g[kEdgeStabStates]{};   uint32_t est_c[kEdgeStabStates]{};
                                    float est_pg[kEdgeStabStates]{};  uint32_t est_pc[kEdgeStabStates]{};
                                    float bias_g = 0.0f;              uint32_t bias_c = 0u;
                                    float bias_pg = 0.0f;             uint32_t bias_pc = 0u;

                                    auto ingest = [&](const std::vector<QatGradRec>& vec, bool is_pair) {
                                        for (const auto& rec : vec) {
                                            switch (rec.kind) {
                                                case 0u: {
                                                    const uint32_t cid = rec.idx;
                                                    if ((sc.w_cnt[cid] | sc.w_pair_cnt[cid]) == 0u) sc.touched.push_back(cid);
                                                    if (is_pair) {
                                                        sc.w_pair_sum[cid] += rec.g;
                                                        sc.w_pair_cnt[cid] += 1u;
                                                    } else {
                                                        sc.w_sum[cid] += rec.g;
                                                        sc.w_cnt[cid] += 1u;
                                                    }
                                                    break;
                                                }
                                                case 1u: if (is_pair) { surp_pg[rec.idx] += rec.g; surp_pc[rec.idx] += 1u; } else { surp_g[rec.idx] += rec.g; surp_c[rec.idx] += 1u; } break;
                                                case 2u: if (is_pair) { par_pg[rec.idx]  += rec.g; par_pc[rec.idx]  += 1u; } else { par_g[rec.idx]  += rec.g; par_c[rec.idx]  += 1u; } break;
                                                case 3u: if (is_pair) { pot_pg[rec.idx]  += rec.g; pot_pc[rec.idx]  += 1u; } else { pot_g[rec.idx]  += rec.g; pot_c[rec.idx]  += 1u; } break;
                                                case 4u: if (is_pair) { est_pg[rec.idx]  += rec.g; est_pc[rec.idx]  += 1u; } else { est_g[rec.idx]  += rec.g; est_c[rec.idx]  += 1u; } break;
                                                case 5u: if (is_pair) { bias_pg          += rec.g; bias_pc          += 1u; } else { bias_g          += rec.g; bias_c          += 1u; } break;
                                                default: break;
                                            }
                                        }
                                    };
                                    for (int t = 0; t < n_threads; ++t) {
                                        ingest(t_qgrads[static_cast<size_t>(t)][static_cast<size_t>(st)], false);
                                    }
                                    for (int t = 0; t < n_threads; ++t) {
                                        ingest(t_qpair_grads[static_cast<size_t>(t)][static_cast<size_t>(st)], true);
                                    }

                                    for (uint32_t cid : sc.touched) {
                                        const uint32_t wc = sc.w_cnt[cid];
                                        const uint32_t pc = sc.w_pair_cnt[cid];
                                        const float g_avg = ((wc > 0u) ? (sc.w_sum[cid] / static_cast<float>(wc)) : 0.0f)
                                                          + ((pc > 0u) ? (sc.w_pair_sum[cid] / static_cast<float>(pc)) : 0.0f);
                                        sc.w_sum[cid] = 0.0f; sc.w_cnt[cid] = 0u;
                                        sc.w_pair_sum[cid] = 0.0f; sc.w_pair_cnt[cid] = 0u;
                                        const int8_t g = canon_grp[cid];
                                        const float Q   = (g < 0) ? 1024.0f : qs.Q_grp[g];
                                        const float lim = (g < 0) ? 31.5f   : qs.lim_grp[g];
                                        apply_ste_update(qs.w_canon[cid], qs.w_init[cid], qs.w_fq[cid],
                                                         qs.w_m[cid], qs.w_v[cid], qs.w_step[cid],
                                                         g_avg, Q, lim,
                                                         use_qat_ema ? &qs.w_ema[cid] : nullptr, ema_beta_main);
                                    }
                                    for (int i = 0; i < kSurplusStates; ++i) {
                                        if ((surp_c[i] | surp_pc[i]) == 0u) continue;
                                        const float g_avg = ((surp_c[i] > 0u) ? (surp_g[i] / static_cast<float>(surp_c[i])) : 0.0f)
                                                          + ((surp_pc[i] > 0u) ? (surp_pg[i] / static_cast<float>(surp_pc[i])) : 0.0f);
                                        apply_ste_update(qs.surplus[static_cast<size_t>(i)], qs.surplus_init[static_cast<size_t>(i)],
                                                         qs.surplus_fq[static_cast<size_t>(i)], qs.surplus_m[static_cast<size_t>(i)],
                                                         qs.surplus_v[static_cast<size_t>(i)], qs.surplus_step[static_cast<size_t>(i)],
                                                         g_avg, 1024.0f, 31.5f,
                                                         use_qat_ema ? &qs.surplus_ema[static_cast<size_t>(i)] : nullptr, ema_beta_small);
                                    }
                                    for (int i = 0; i < kParityStates; ++i) {
                                        if ((par_c[i] | par_pc[i]) == 0u) continue;
                                        const float g_avg = ((par_c[i] > 0u) ? (par_g[i] / static_cast<float>(par_c[i])) : 0.0f)
                                                          + ((par_pc[i] > 0u) ? (par_pg[i] / static_cast<float>(par_pc[i])) : 0.0f);
                                        apply_ste_update(qs.parity[static_cast<size_t>(i)], qs.parity_init[static_cast<size_t>(i)],
                                                         qs.parity_fq[static_cast<size_t>(i)], qs.parity_m[static_cast<size_t>(i)],
                                                         qs.parity_v[static_cast<size_t>(i)], qs.parity_step[static_cast<size_t>(i)],
                                                         g_avg, 1024.0f, 31.5f,
                                                         use_qat_ema ? &qs.parity_ema[static_cast<size_t>(i)] : nullptr, ema_beta_small);
                                    }
                                    for (int i = 0; i < kPotMobStates; ++i) {
                                        if ((pot_c[i] | pot_pc[i]) == 0u) continue;
                                        const float g_avg = ((pot_c[i] > 0u) ? (pot_g[i] / static_cast<float>(pot_c[i])) : 0.0f)
                                                          + ((pot_pc[i] > 0u) ? (pot_pg[i] / static_cast<float>(pot_pc[i])) : 0.0f);
