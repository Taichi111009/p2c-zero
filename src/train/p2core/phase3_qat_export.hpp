// Responsibility: Phase 1.5 per-stage 3-group shift selection & STE QAT, Phase 3
// post-quantization bias calibration & .p2z export (var[] zero-fill), and train_from_ring_v2().

    P2CorePipelineReport run_phase3_qat_and_export(TrainCtx& ctx, const std::string& out_path) {
        const uint64_t N1 = ctx.N1;
        const uint64_t tail_start = (ctx.cfg.tail_window > 0ULL && N1 > ctx.cfg.tail_window)
            ? (N1 - ctx.cfg.tail_window) : 0ULL;
        const size_t step_sz = static_cast<size_t>(std::max(256, ctx.cfg.batch_size));
        std::vector<uint64_t> order;
        auto build_epoch_order = [&](std::vector<uint64_t>& out_order) {
            ctx.build_epoch_order(out_order, rng_);
        };
        auto filter_and_weight_sample = [&](uint64_t idx, const Sample32& s, double& target_d, double& wt,
                                            double* out_hard_target = nullptr) noexcept -> bool {
            return ctx.filter_and_weight_sample(idx, s, target_d, wt, out_hard_target);
        };
        auto is_extra_idx  = [&](uint64_t gidx) noexcept -> bool { return ctx.is_extra_idx(gidx); };
        auto is_extra2_idx = [&](uint64_t gidx) noexcept -> bool { return ctx.is_extra2_idx(gidx); };
        auto is_extra3_idx = [&](uint64_t gidx) noexcept -> bool { return ctx.is_extra3_idx(gidx); };
        auto is_extra4_idx = [&](uint64_t gidx) noexcept -> bool { return ctx.is_extra4_idx(gidx); };
        auto mid22_of      = [&](int st_id) noexcept -> int { return ctx.mid22_of(st_id); };
        auto adamw_update  = [](float& param, float& m, float& v, uint32_t& step_cnt,
                                float grad, float lr, float wd, float clamp_abs) noexcept {
            adamw_update_lut(param, m, v, step_cnt, grad, lr, wd, clamp_abs);
        };
        auto evaluate_val  = [&](bool use_nl, std::vector<double>* per_stage_mae = nullptr) -> P2CoreValReport {
            return evaluate_val_ctx(ctx, use_nl, per_stage_mae);
        };
        auto& p1_st_mae      = ctx.p1_st_mae;
        auto& val_pair_cache = ctx.val_pair_cache;
        auto& val_pairs      = ctx.val_pairs;
        const auto t0        = ctx.t0;
        (void)tail_start; (void)step_sz; (void)order; (void)mid22_of;
        (void)adamw_update; (void)evaluate_val; (void)p1_st_mae;
        (void)val_pair_cache; (void)val_pairs; (void)t0;
        (void)build_epoch_order; (void)filter_and_weight_sample;
        (void)is_extra_idx; (void)is_extra2_idx; (void)is_extra3_idx; (void)is_extra4_idx;
        auto& cfg = ctx.cfg;
        auto& rep = ctx.rep;
        auto& pmap = ctx.pmap;
        auto& train_idx = ctx.train_idx;
        auto& val_idx = ctx.val_idx;
        auto& train_pairs = ctx.train_pairs;
        auto& stages = ctx.stages;
        auto& glob_lvl = ctx.glob_lvl;
        auto& c6_lvls = ctx.c6_lvls;
        auto& mid22_lvls = ctx.mid22_lvls;
        auto& hier_folded = ctx.hier_folded;
        auto& trainer_pool = ctx.trainer_pool;
        auto& lifted_hmap = ctx.lifted_hmap;
        auto& val_cache = ctx.val_cache;
        auto& ens_cache = ctx.ens_cache;
        auto& built_fm16 = ctx.built_fm16;
        auto& built_ds = ctx.built_ds;
        auto& built_ds32 = ctx.built_ds32;
        auto& built_v5   = ctx.built_v5;
        auto& has_built_v5 = ctx.has_built_v5;
        auto& has_built_fm = ctx.has_built_fm;
        auto& has_built_ds = ctx.has_built_ds;
        auto& has_built_nl = ctx.has_built_nl;
        const int n_stages = ctx.n_stages;
        const bool is_60 = ctx.is_60;
        const int n_threads = ctx.n_threads;
        const auto& tbl = EvalT::tables();
        (void)pmap; (void)glob_lvl; (void)c6_lvls; (void)mid22_lvls; (void)hier_folded;
        (void)val_idx; (void)train_pairs; (void)lifted_hmap; (void)val_cache; (void)ens_cache;
        (void)built_fm16; (void)built_ds; (void)built_ds32; (void)built_v5; (void)has_built_v5;
        (void)has_built_fm; (void)has_built_ds; (void)has_built_nl;
        (void)n_stages; (void)is_60; (void)n_threads; (void)tbl;
        auto at_merged = [&](uint64_t gidx) -> const Sample32& { return ctx.at_merged(gidx); };
        auto ownership_at_merged = [&](uint64_t gidx) noexcept -> Ownership16 { return ctx.ownership_at_merged(gidx); };
        auto is_dag_idx = [&](uint64_t gidx) noexcept -> bool { return ctx.is_dag_idx(gidx); };
        auto stage_of = [&](int ply) noexcept -> int { return ctx.stage_of(ply); };
        auto coarse_of_st = [&](int st_id) noexcept -> int { return ctx.coarse_of_st(st_id); };
        auto loss_grad_scalar = [&](int st_id, float pred, float target) noexcept -> float { return ctx.loss_grad_scalar(st_id, pred, target); };
        auto ds_uses_exact_mob = [&]() noexcept -> bool { return ctx.ds_uses_exact_mob(); };
        auto eval_built_fm_q3 = [&](int st_id, const uint16_t eff[kNumPatterns], uint8_t dp, uint8_t par_i, uint8_t pot_i, uint8_t est_i, uint8_t my_mob = 0u, uint8_t opp_mob = 0u, const typename EvalT::StageTableV3* qtab = nullptr) noexcept -> int32_t {
            return ctx.eval_built_fm_q3(st_id, eff, dp, par_i, pot_i, est_i, my_mob, opp_mob, qtab);
        };
        auto forward_hpf_linear = [&](int st_id, const uint16_t eff[kNumPatterns], float g_out[kNumGroups], int disc_p = 0, uint8_t par_idx = 0u, uint8_t pot_idx = 32u, uint8_t stab_idx = 16u) noexcept -> float {
            return ctx.forward_hpf_linear(st_id, eff, g_out, disc_p, par_idx, pot_idx, stab_idx);
        };
        (void)at_merged; (void)ownership_at_merged; (void)is_dag_idx;
        (void)stage_of; (void)coarse_of_st; (void)loss_grad_scalar;
        (void)ds_uses_exact_mob; (void)eval_built_fm_q3; (void)forward_hpf_linear;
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
                    std::vector<std::vector<uint8_t>> visited(static_cast<size_t>(n_stages), std::vector<uint8_t>(C_c, 0u));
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
                    trainer_pool->run([&](int tid) {
                        std::vector<float> vals;
                        vals.reserve(C_c / 2u);
                        for (int st = tid; st < n_stages; st += n_threads) {
                            const uint8_t*  vis_st = visited[static_cast<size_t>(st)].data();
                            const auto& sw  = stages[static_cast<size_t>(st)].w;
                            for (int g = 0; g < 3; ++g) {
                                vals.clear();
                                for (uint32_t cid = 0u; cid < C_c; ++cid) {
                                    const bool is_vis = (vis_st[cid] != 0u);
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
                        if constexpr (EvalT::kPatternVer >= 3) {
                            if (has_built_v5 && built_v5) {
                                int32_t t_lin_q3[kNumTypes]{};
                                float t_fp[kNumTypes]{};
                                for (int p = 0; p < kNumPatterns; ++p) {
                                    const uint32_t cid = hmap.raw_to_canon[tbl.w_off[static_cast<size_t>(p)] + eff[p]];
                                    const float wv = wfq[cid];
                                    sum += wv;
                                    t_fp[tbl.pats[static_cast<size_t>(p)].type_id] += wv;
                                }
                                typename EvalT::StageTableV3 tmp_tab{};
                                tmp_tab.stage_shift_a = stage_shifts[static_cast<size_t>(st_id)][0];
                                tmp_tab.stage_shift_b = stage_shifts[static_cast<size_t>(st_id)][1];
                                tmp_tab.stage_shift_c = stage_shifts[static_cast<size_t>(st_id)][2];
                                tmp_tab.surplus[dp] = static_cast<int16_t>(std::clamp<long>(
                                    std::lround(static_cast<double>(qs.surplus_fq[static_cast<size_t>(dp)]) * 1024.0), -32767L, 32767L));
                                tmp_tab.parity_lut[par_i] = static_cast<int16_t>(std::clamp<long>(
                                    std::lround(static_cast<double>(qs.parity_fq[static_cast<size_t>(par_i)]) * 1024.0), -32767L, 32767L));
                                tmp_tab.potmob_diff[pot_i] = static_cast<int16_t>(std::clamp<long>(
                                    std::lround(static_cast<double>(qs.potmob_fq[static_cast<size_t>(pot_i)]) * 1024.0), -32767L, 32767L));
                                tmp_tab.edge_stab_diff[est_i] = static_cast<int16_t>(std::clamp<long>(
                                    std::lround(static_cast<double>(qs.estab_fq[static_cast<size_t>(est_i)]) * 1024.0), -32767L, 32767L));
                                for (int tid = 0; tid < kNumTypes; ++tid) {
                                    t_lin_q3[tid] = static_cast<int32_t>(std::llround(static_cast<double>(t_fp[tid]) * 1024.0));
                                }
                                sum += static_cast<float>(EvalT::eval_v5_hybrid_q3_from_eff_tlin(
                                    *built_v5, tmp_tab, st_id, eff, t_lin_q3,
                                    static_cast<uint8_t>(dp), par_i, pot_i, est_i,
                                    my_mob, opp_mob, EvalT::v5_orig_canon_luts())) * (1.0f / 1024.0f);
                                return sum;
                            }
                        }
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

                    std::vector<uint64_t> q_porder = train_pairs;
                    size_t q_pair_cursor = 0u;
                    const size_t q_ep_n = train_idx.size();
                    const size_t q_batches_per_ep = (q_ep_n + step_sz - 1u) / step_sz;
                    const size_t q_total_batches = std::max<size_t>(1u, static_cast<size_t>(cfg.qat_epochs) * q_batches_per_ep);
                    size_t q_global_batch = 0u;
                    const float q_pair_ratio = (cfg.pcg_pair_weight > 0.0f) ? (cfg.qat_pair_weight / cfg.pcg_pair_weight) : 0.0f;
                    (void)q_pair_ratio;

                    for (int ep = 0; ep < cfg.qat_epochs; ++ep) {
                        build_epoch_order(order);
                        if (!q_porder.empty()) {
                            std::shuffle(q_porder.begin(), q_porder.end(), rng_);
                        }
                        q_pair_cursor = 0u;

                        const size_t q_ord_sz = order.size();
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

                            const size_t q_psz = q_porder.size();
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
                                {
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
                                    {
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
            if (built_v5) {
                qw->v5_table.assign(1u, *built_v5);
            } else if (built_ds32) {
                qw->ds_table32.assign(1u, *built_ds32);
            } else if (built_ds) {
                qw->ds_table.assign(1u, *built_ds);
            } else if (built_fm16) {
                qw->fm_table.assign(1u, *built_fm16);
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
                            fp_raw += static_cast<double>(eval_built_fm_q3(st_id, eff, dp, pm, po, es, mm, om, &qw->stages[static_cast<size_t>(st_id)])) / 1024.0;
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

        if (!has_built_nl) {
            rep.phase2_val = rep.phase1_val;
        }

        // Release lifted canonical map now that Phase 1.5 QAT is complete
        lifted_hmap.reset();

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
            uint8_t* dst_var = qw->var_ptr(st_id);
            std::memset(dst_var, 0, static_cast<size_t>(kVarStates));
            var_unseen_cnt += static_cast<uint64_t>(kVarStates);
            var_zero_cnt   += static_cast<uint64_t>(kVarStates);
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
                    fp += static_cast<float>(eval_built_fm_q3(st_id, vc.eff, vc.dp, vc.pmask, vc.pot_i, vc.stab_i, vc.my_mob, vc.opp_mob, &qw->stages[static_cast<size_t>(st_id)])) / 1024.0f;
                }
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

    P2CorePipelineReport train_from_ring_v2(const MmapRingBufferV2& ring,
                                            const std::string& out_path,
                                            const P2CoreTrainConfig& cfg_in,
                                            const MmapRingBufferV2* extra_ring = nullptr,
                                            const MmapRingBufferV2* dag_ring = nullptr,
                                            const MmapRingBufferV2* extra_ring2 = nullptr,
                                            const MmapRingBufferV2* extra_ring3 = nullptr,
                                            const MmapRingBufferV2* extra_ring4 = nullptr) {
        TrainCtx ctx{ring, extra_ring, dag_ring, extra_ring2, extra_ring3, extra_ring4};
        ctx.t0  = std::chrono::steady_clock::now();
        ctx.cfg = cfg_in;
        if (ctx.cfg.use_pcg) {
            std::fprintf(stderr, "Warning: --pcg solver removed in E53-Prep; falling back to AdamW.\n");
            ctx.cfg.use_pcg = false;
        }
        if (!prepare_dataset_and_distill(ctx)) return ctx.rep;
        run_phase1_adamw(ctx);
        run_phase2_dispatch(ctx);
        return run_phase3_qat_and_export(ctx, out_path);
    }

private:
    static inline uint64_t splitmix64(uint64_t x) noexcept {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    std::mt19937_64 rng_;
