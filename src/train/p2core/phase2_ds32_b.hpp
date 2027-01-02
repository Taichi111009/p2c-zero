// Responsibility: Phase 2.5 LP-FT Joint fine-tuning (D4-canonical linear + Dual-SCReLU),
// per-stage validation gating, ownership aux MAE audit, and Phase 2 dispatcher.

    template <int kRank,
              typename DsRowsVec, typename DsMobVec, typename DsL2Vec,
              typename OwnAccVec, typename DsGradsVec, typename HlGradsVec,
              typename MobGradsVec, typename L2AccVec,
              typename ExtractFn, typename ApplyFn, typename FwdFn, typename BwdFn>
    void run_phase2_ds_joint_impl(
        TrainCtx& ctx,
        bool use_mob, bool use_lin_mob, bool use_pw, bool use_p10, bool use_l2, bool use_hl, bool use_own,
        const std::array<std::vector<uint16_t>, EvalT::kFmNumTypes>& canon8_compact,
        const std::array<uint32_t, EvalT::kFmNumTypes>& c8_off,
        uint32_t row_surplus, uint32_t row_parity, uint32_t row_potmob, uint32_t row_estab,
        uint32_t row_mymob, uint32_t row_oppmob, uint32_t row_wpos, uint32_t row_wneg, uint32_t row_bias,
        uint32_t row_wpair,
        DsRowsVec& ds_rows, DsMobVec& ds_lin_mob, DsL2Vec& ds_l2,
        float hl_w[33][2 * kRank], float hl_b[33],
        const detail::OwnLocalTable& own_ltbl,
        float own_gw[detail::kOwnGlobalOrbits][2 * kRank], float own_gb[detail::kOwnGlobalOrbits],
        float own_lw[5][5][2 * kRank], float own_lb[5][5],
        OwnAccVec& t_own_acc,
        DsGradsVec& t_ds_grads, HlGradsVec& t_hl_grads, MobGradsVec& t_mob_grads, L2AccVec& t_l2_acc,
        size_t ds_batches_per_ep,
        std::vector<uint64_t>& ds_order,
        ExtractFn& extract_ds_rows, ApplyFn& apply_ds_updates, FwdFn& forward_ds_only, BwdFn& push_ds_backward) {
        if constexpr (EvalT::kPatternVer >= 3) {
            constexpr int kHDim    = 2 * kRank;
            using DsRowGrad    = typename DsGradsVec::value_type::value_type;
            using DsHlGrad     = typename HlGradsVec::value_type::value_type;
            using DsMobGradRec = typename MobGradsVec::value_type::value_type;
            using DsL2GradAcc  = typename L2AccVec::value_type;
            auto adamw_update = [](float& param, float& m, float& v, uint32_t& step_cnt,
                                   float grad, float lr, float wd, float clamp_abs) noexcept {
                adamw_update_lut(param, m, v, step_cnt, grad, lr, wd, clamp_abs);
            };
            (void)adamw_update;
            constexpr float q_zero[kRank]{};
            const uint64_t N1 = ctx.N1;
            const uint64_t tail_start = (ctx.cfg.tail_window > 0ULL && N1 > ctx.cfg.tail_window)
                ? (N1 - ctx.cfg.tail_window) : 0ULL;
            auto is_extra_idx  = [&](uint64_t gidx) noexcept -> bool { return ctx.is_extra_idx(gidx); };
            auto is_extra2_idx = [&](uint64_t gidx) noexcept -> bool { return ctx.is_extra2_idx(gidx); };
            auto is_extra3_idx = [&](uint64_t gidx) noexcept -> bool { return ctx.is_extra3_idx(gidx); };
            auto is_extra4_idx = [&](uint64_t gidx) noexcept -> bool { return ctx.is_extra4_idx(gidx); };
            auto mid22_of      = [&](int st_id) noexcept -> int { return ctx.mid22_of(st_id); };
            (void)q_zero; (void)N1; (void)tail_start; (void)mid22_of;
            (void)is_extra_idx; (void)is_extra2_idx; (void)is_extra3_idx; (void)is_extra4_idx;
            const auto& p1_st_mae  = ctx.p1_st_mae;
            const size_t step_sz   = static_cast<size_t>(std::max(256, ctx.cfg.batch_size));
            auto build_epoch_order = [&](std::vector<uint64_t>& out_order) {
                ctx.build_epoch_order(out_order, rng_);
            };
            auto filter_and_weight_sample = [&](uint64_t idx, const Sample32& s, double& target_d, double& wt,
                                                double* out_hard_target = nullptr) noexcept -> bool {
                return ctx.filter_and_weight_sample(idx, s, target_d, wt, out_hard_target);
            };
            (void)step_sz; (void)build_epoch_order; (void)filter_and_weight_sample;
            (void)use_l2; (void)t_l2_acc; (void)hl_w; (void)hl_b; (void)t_hl_grads;
            (void)own_ltbl; (void)own_gw; (void)own_gb; (void)own_lw; (void)own_lb; (void)t_own_acc;
            (void)t_ds_grads; (void)t_mob_grads;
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
        auto& has_built_fm = ctx.has_built_fm;
        auto& has_built_ds = ctx.has_built_ds;
        auto& has_built_nl = ctx.has_built_nl;
        const int n_stages = ctx.n_stages;
        const bool is_60 = ctx.is_60;
        const int n_threads = ctx.n_threads;
        const auto& tbl = EvalT::tables();
        (void)pmap; (void)glob_lvl; (void)c6_lvls; (void)mid22_lvls; (void)hier_folded;
        (void)val_idx; (void)train_pairs; (void)lifted_hmap; (void)val_cache; (void)ens_cache;
        (void)built_fm16; (void)built_ds; (void)built_ds32;
        (void)has_built_fm; (void)has_built_ds; (void)has_built_nl;
        (void)n_stages; (void)is_60; (void)n_threads; (void)tbl;
        auto at_merged = [&](uint64_t gidx) -> const Sample32& { return ctx.at_merged(gidx); };
        auto ownership_at_merged = [&](uint64_t gidx) noexcept -> Ownership16 { return ctx.ownership_at_merged(gidx); };
        auto is_dag_idx = [&](uint64_t gidx) noexcept -> bool { return ctx.is_dag_idx(gidx); };
        auto stage_of = [&](int ply) noexcept -> int { return ctx.stage_of(ply); };
        auto coarse_of_st = [&](int st_id) noexcept -> int { return ctx.coarse_of_st(st_id); };
        auto loss_grad_scalar = [&](int st_id, float pred, float target) noexcept -> float { return ctx.loss_grad_scalar(st_id, pred, target); };
        auto ds_uses_exact_mob = [&]() noexcept -> bool { return ctx.ds_uses_exact_mob(); };
        auto eval_built_fm_q3 = [&](int st_id, const uint16_t eff[kNumPatterns], uint8_t dp, uint8_t par_i, uint8_t pot_i, uint8_t est_i, uint8_t my_mob = 0u, uint8_t opp_mob = 0u) noexcept -> int32_t {
            return ctx.eval_built_fm_q3(st_id, eff, dp, par_i, pot_i, est_i, my_mob, opp_mob);
        };
        auto forward_hpf_linear = [&](int st_id, const uint16_t eff[kNumPatterns], float g_out[kNumGroups], int disc_p = 0, uint8_t par_idx = 0u, uint8_t pot_idx = 32u, uint8_t stab_idx = 16u) noexcept -> float {
            return ctx.forward_hpf_linear(st_id, eff, g_out, disc_p, par_idx, pot_idx, stab_idx);
        };
        (void)at_merged; (void)ownership_at_merged; (void)is_dag_idx;
        (void)stage_of; (void)coarse_of_st; (void)loss_grad_scalar;
        (void)ds_uses_exact_mob; (void)eval_built_fm_q3; (void)forward_hpf_linear;
                // Phase 2.5: LP-FT Joint fine-tuning (D4-canonical linear + Dual-SCReLU + Exact Mobility + PairRank)
                struct JointLinStage {
                    std::vector<float>    w_canon, w_anchor, w_m, w_v;
                    std::vector<uint32_t> w_step;
                    std::array<float, kSurplusStates>    surplus{}, surplus_anchor{}, surplus_m{}, surplus_v{};
                    std::array<uint32_t, kSurplusStates> surplus_step{};
                    std::array<float, kParityStates>     parity{}, parity_anchor{}, parity_m{}, parity_v{};
                    std::array<uint32_t, kParityStates>  parity_step{};
                    std::array<float, kPotMobStates>     potmob{}, potmob_anchor{}, potmob_m{}, potmob_v{};
                    std::array<uint32_t, kPotMobStates>  potmob_step{};
                    std::array<float, kEdgeStabStates>   estab{}, estab_anchor{}, estab_m{}, estab_v{};
                    std::array<uint32_t, kEdgeStabStates> estab_step{};
                    float    bias = 0.0f, bias_anchor = 0.0f, bias_m = 0.0f, bias_v = 0.0f;
                    uint32_t bias_step = 0u;
                };
                const bool do_joint = (cfg.fm_joint_epochs > 0 && !train_idx.empty());
                std::vector<JointLinStage> j_lin;
                auto apply_jlin_to_stage = [&](int st, bool use_anchor) {
                    const HierParentMap& hmap = *lifted_hmap;
                    const auto& jl = j_lin[static_cast<size_t>(st)];
                    auto& dst = stages[static_cast<size_t>(st)];
                    const auto& wc = use_anchor ? jl.w_anchor : jl.w_canon;
                    for (uint32_t raw = 0u; raw < static_cast<uint32_t>(kTotalStates); ++raw) {
                        dst.w[raw] = wc[hmap.raw_to_canon[raw]];
                    }
                    dst.surplus = use_anchor ? jl.surplus_anchor : jl.surplus;
                    const auto& pa = use_anchor ? jl.parity_anchor : jl.parity;
                    for (size_t i = 0; i < static_cast<size_t>(kParityStates); ++i) {
                        dst.parity[i] = pa[kParityCanon[i]];
                    }
                    dst.potmob = use_anchor ? jl.potmob_anchor : jl.potmob;
                    dst.estab  = use_anchor ? jl.estab_anchor  : jl.estab;
                    dst.bias   = use_anchor ? jl.bias_anchor   : jl.bias;
                };

                if (do_joint) {
                    if (!lifted_hmap) {
                        lifted_hmap = std::make_unique<HierParentMap>(build_hier_parent_map());
                    }
                    const HierParentMap& hmap = *lifted_hmap;
                    const uint32_t C_c = hmap.C_c;
                    std::vector<uint32_t> canon_rep(C_c, 0u);
                    {
                        std::vector<uint8_t> seen_rep(C_c, 0u);
                        for (int tid = 0; tid < kNumTypes; ++tid) {
                            const auto& ts = tbl.types[static_cast<size_t>(tid)];
                            for (uint32_t s = 0; s < ts.state_count; ++s) {
                                const uint32_t raw = ts.w_offset + s;
                                const uint32_t cid = hmap.raw_to_canon[raw];
                                if (!seen_rep[cid]) {
                                    seen_rep[cid]  = 1u;
                                    canon_rep[cid] = raw;
                                }
                            }
                        }
                    }

                    j_lin.resize(static_cast<size_t>(n_stages));
                    trainer_pool->run([&](int tid) {
                        for (int st = tid; st < n_stages; st += n_threads) {
                            const auto& src = stages[static_cast<size_t>(st)];
                            auto& jl = j_lin[static_cast<size_t>(st)];
                            jl.w_canon.resize(C_c, 0.0f);
                            jl.w_anchor.resize(C_c, 0.0f);
                            jl.w_m.assign(C_c, 0.0f);
                            jl.w_v.assign(C_c, 0.0f);
                            jl.w_step.assign(C_c, 0u);
                            for (uint32_t cid = 0u; cid < C_c; ++cid) {
                                const float v = src.w[canon_rep[cid]];
                                jl.w_canon[cid]  = v;
                                jl.w_anchor[cid] = v;
                            }
                            jl.surplus        = src.surplus;
                            jl.surplus_anchor = src.surplus;
                            for (size_t i = 0; i < static_cast<size_t>(kParityStates); ++i) {
                                const float v = src.parity[kParityCanon[i]];
                                jl.parity[i]        = v;
                                jl.parity_anchor[i] = v;
                            }
                            jl.potmob        = src.potmob;
                            jl.potmob_anchor = src.potmob;
                            jl.estab         = src.estab;
                            jl.estab_anchor  = src.estab;
                            jl.bias          = src.bias;
                            jl.bias_anchor   = src.bias;
                        }
                    });

                    auto forward_joint_lin = [&](int st_id, const uint16_t eff[kNumPatterns],
                                                 uint8_t dp, uint8_t par_i, uint8_t pot_i, uint8_t est_i) noexcept -> float {
                        const auto& jl = j_lin[static_cast<size_t>(st_id)];
                        float sum = jl.bias + jl.surplus[dp] + jl.parity[par_i] + jl.potmob[pot_i] + jl.estab[est_i];
                        for (int p = 0; p < kNumPatterns; ++p) {
                            sum += jl.w_canon[hmap.raw_to_canon[tbl.w_off[static_cast<size_t>(p)] + eff[p]]];
                        }
                        return sum;
                    };

                    struct JointLinGradRec {
                        uint8_t  kind;
                        uint32_t idx;
                        float    g;
                    };
                    std::vector<std::vector<std::vector<JointLinGradRec>>> t_jlin_grads(
                        static_cast<size_t>(n_threads),
                        std::vector<std::vector<JointLinGradRec>>(static_cast<size_t>(n_stages)));
                    const bool do_jpair = (cfg.fm_joint_pair_weight > 0.0f && !train_pairs.empty());
                    std::vector<uint64_t> jp_order = do_jpair ? train_pairs : std::vector<uint64_t>{};
                    std::vector<std::vector<std::vector<JointLinGradRec>>> t_jlin_pair_grads;
                    std::vector<std::vector<DsRowGrad>>    t_ds_pair_grads;
                    std::vector<std::vector<DsMobGradRec>> t_mob_pair_grads;
                    if (do_jpair) {
                        t_jlin_pair_grads.assign(
                            static_cast<size_t>(n_threads),
                            std::vector<std::vector<JointLinGradRec>>(static_cast<size_t>(n_stages)));
                        t_ds_pair_grads.resize(static_cast<size_t>(n_threads));
                        if (use_lin_mob) t_mob_pair_grads.resize(static_cast<size_t>(n_threads));
                    }

                    struct JLinScratch {
                        std::vector<double>   w_sum;
                        std::vector<uint32_t> w_cnt;
                        std::vector<double>   w_pair_sum;
                        std::vector<uint32_t> w_pair_cnt;
                        std::vector<uint32_t> w_stamp;
                        std::vector<uint32_t> w_touched;
                        uint32_t              w_gen = 0u;
                    };
                    std::vector<JLinScratch> j_scratch(static_cast<size_t>(n_threads));
                    for (auto& sc : j_scratch) {
                        sc.w_sum.assign(C_c, 0.0);
                        sc.w_cnt.assign(C_c, 0u);
                        if (do_jpair) {
                            sc.w_pair_sum.assign(C_c, 0.0);
                            sc.w_pair_cnt.assign(C_c, 0u);
                        }
                        sc.w_stamp.assign(C_c, 0u);
                        sc.w_touched.reserve(4096u);
                    }

                    const size_t j_total_batches = static_cast<size_t>(cfg.fm_joint_epochs) * ds_batches_per_ep;
                    size_t j_global_batch = 0u;

                    for (int ep = 0; ep < cfg.fm_joint_epochs; ++ep) {
                        build_epoch_order(ds_order);
                        if (do_jpair) std::shuffle(jp_order.begin(), jp_order.end(), rng_);
                        size_t jp_cursor = 0u;
                        for (size_t b0 = 0; b0 < ds_order.size(); b0 += step_sz) {
                            const size_t b1 = std::min(ds_order.size(), b0 + step_sz);
                            const size_t bn = b1 - b0;
                            const size_t n_pr = do_jpair ? std::min<size_t>(512u, jp_order.size()) : 0u;
                            const double prog = (j_total_batches > 1u)
                                ? (static_cast<double>(j_global_batch) / static_cast<double>(j_total_batches - 1u))
                                : 0.0;
                            const float cos_f  = static_cast<float>(0.5 * (1.0 + std::cos(3.14159265358979323846 * prog)));
                            const float lr_fm  = cfg.fm_joint_lr_end + (cfg.fm_joint_lr_start - cfg.fm_joint_lr_end) * cos_f;
                            const float lr_lin = lr_fm * cfg.fm_joint_lin_lr_ratio;
                            ++j_global_batch;

                            trainer_pool->run([&](int tid) {
                                auto& dg_out = t_ds_grads[static_cast<size_t>(tid)];
                                auto& hg_out = t_hl_grads[static_cast<size_t>(tid)];
                                dg_out.clear();
                                hg_out.clear();
                                if (use_lin_mob) t_mob_grads[static_cast<size_t>(tid)].clear();
                                if (use_own) t_own_acc[static_cast<size_t>(tid)].clear();
                                if (use_l2)  t_l2_acc[static_cast<size_t>(tid)].clear();
                                auto& jg_st = t_jlin_grads[static_cast<size_t>(tid)];
                                for (int st = 0; st < n_stages; ++st) jg_st[static_cast<size_t>(st)].clear();
                                if (do_jpair) {
                                    t_ds_pair_grads[static_cast<size_t>(tid)].clear();
                                    if (use_lin_mob) t_mob_pair_grads[static_cast<size_t>(tid)].clear();
                                    auto& jpg_st = t_jlin_pair_grads[static_cast<size_t>(tid)];
                                    for (int st = 0; st < n_stages; ++st) jpg_st[static_cast<size_t>(st)].clear();
                                }

                                const size_t s0 = b0 + (bn * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                                const size_t s1 = b0 + (bn * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                                uint16_t eff[kNumPatterns];
                                uint32_t frows[44]{};
                                for (size_t i = s0; i < s1; ++i) {
                                    const uint64_t gidx = ds_order[i];
                                    const Sample32& s = at_merged(gidx);
                                    double target_d = 0.0, wt_d = 0.0, hard_target_d = 0.0;
                                    if (!filter_and_weight_sample(gidx, s, target_d, wt_d, &hard_target_d)) continue;
                                    const float wt = static_cast<float>(wt_d);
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

                                    const float pred_lin = forward_joint_lin(st_id, eff, dp, par_i, pot_i, est_i);
                                    extract_ds_rows(eff, dp, par_i, pot_i, est_i, mm, om, frows);

                                    float S[kRank], s_clamped[kRank];
                                    const float ds_out_tmp = forward_ds_only(st_id, frows, mm, om, S, s_clamped);
                                    const float pred = pred_lin + ds_out_tmp;
                                    const float target_f = static_cast<float>(target_d);
                                    const int bk = sample_ts_bound_kind(s);
                                    if ((bk == 1 && pred >= target_f) || (bk == -1 && pred <= target_f)) continue;
                                    const float g_val = wt * loss_grad_scalar(st_id, pred, target_f);

                                    float aux_S[kRank]{};
                                    bool has_aux_s = false;
                                    if (use_hl) {
                                        DsHlGrad hgr{};
                                        float out_dh[kHDim]{};
                                        bool d_in_rng[kRank]{};
                                        for (int f = 0; f < kRank; ++f) {
                                            hgr.h[f] = s_clamped[f];
                                            const float raw_d = 0.5f * (s_clamped[f] * s_clamped[f]);
                                            d_in_rng[f] = (raw_d < 32.0f);
                                            hgr.h[kRank + f] = std::clamp(raw_d, -32.0f, 32.0f);
                                        }
                                        if (!ens_cache.empty() && cfg.distill_hl_alpha > 0.0f &&
                                            ply < cfg.distill_max_ply &&
                                            ens_cache[static_cast<size_t>(gidx)].std_q8 != 0xFFFFu) {
                                            const auto et = ens_cache[static_cast<size_t>(gidx)];
                                            const float ens_mu = static_cast<float>(et.mean_q8) / 256.0f;
                                            const float ens_sd = static_cast<float>(et.std_q8) / 256.0f;
                                            (void)detail::eval_hl_gauss_33_mix_loss_grad<kHDim>(
                                                hgr.h, static_cast<float>(hard_target_d), wt * cfg.fm_hl_weight,
                                                hl_w, hl_b, hgr.dl, out_dh, ens_mu, ens_sd, cfg.distill_hl_alpha);
                                        } else {
                                            (void)detail::eval_hl_gauss_33_loss_grad<kHDim>(
                                                hgr.h, target_f, wt * cfg.fm_hl_weight, hl_w, hl_b, hgr.dl, out_dh);
                                        }
                                        for (int f = 0; f < kRank; ++f) {
                                            const float dh_d = d_in_rng[f] ? out_dh[kRank + f] : 0.0f;
                                            aux_S[f] += out_dh[f] + dh_d * s_clamped[f];
                                        }
                                        has_aux_s = true;
                                        hg_out.push_back(hgr);
                                    }
                                    float own_gv[16][kRank];
                                    const float (*own_gv_ptr)[kRank] = nullptr;
                                    if (use_own) {
                                        const Ownership16 own = ownership_at_merged(gidx);
                                        if (own.valid()) {
                                            const float* v_inst[16];
                                            for (int k = 0; k < 16; ++k) {
                                                const int fj = use_p10 ? EvalT::kP10OwnFrowIdx[static_cast<size_t>(k)] : k;
                                                v_inst[k] = ds_rows[frows[fj]].w;
                                            }
                                            float own_S[kRank], own_Q[kRank];
                                            (void)detail::eval_fm_ownership_aux_loss_grad<kRank>(
                                                s_clamped, q_zero, v_inst, own, wt * cfg.fm_own_weight, own_ltbl,
                                                own_gw, own_gb, own_lw, own_lb, t_own_acc[static_cast<size_t>(tid)],
                                                own_S, own_Q, own_gv);
                                            for (int f = 0; f < kRank; ++f) aux_S[f] += own_S[f];
                                            has_aux_s = true;
                                            own_gv_ptr = own_gv;
                                        }
                                    }

                                    push_ds_backward(dg_out, st_id, frows, S, g_val,
                                                     has_aux_s ? aux_S : nullptr,
                                                     s_clamped, own_gv_ptr,
                                                     use_l2 ? &t_l2_acc[static_cast<size_t>(tid)] : nullptr);
                                    if (use_lin_mob) {
                                        auto& mg_out = t_mob_grads[static_cast<size_t>(tid)];
                                        const uint8_t st8 = static_cast<uint8_t>(st_id);
                                        const uint8_t md_u = static_cast<uint8_t>(64 + 32 + static_cast<int>(mm) - static_cast<int>(om));
                                        mg_out.push_back(DsMobGradRec{st8, mm, g_val});
                                        mg_out.push_back(DsMobGradRec{st8, static_cast<uint8_t>(32u + om), g_val});
                                        mg_out.push_back(DsMobGradRec{st8, md_u, g_val});
                                    }

                                    auto& jg_out = jg_st[static_cast<size_t>(st_id)];
                                    for (int p = 0; p < kNumPatterns; ++p) {
                                        jg_out.push_back(JointLinGradRec{
                                            0u, hmap.raw_to_canon[tbl.w_off[static_cast<size_t>(p)] + eff[p]], g_val});
                                    }
                                    jg_out.push_back(JointLinGradRec{1u, static_cast<uint32_t>(dp), g_val});
                                    jg_out.push_back(JointLinGradRec{2u, static_cast<uint32_t>(par_i), g_val});
                                    jg_out.push_back(JointLinGradRec{3u, static_cast<uint32_t>(pot_i), g_val});
                                    jg_out.push_back(JointLinGradRec{4u, static_cast<uint32_t>(est_i), g_val});
                                    jg_out.push_back(JointLinGradRec{5u, 0u, g_val});
                                }

                                if (n_pr > 0u) {
                                    auto& dpg_out = t_ds_pair_grads[static_cast<size_t>(tid)];
                                    auto& jpg_st  = t_jlin_pair_grads[static_cast<size_t>(tid)];
                                    const size_t jp_sz = jp_order.size();
                                    const size_t pk0 = (n_pr * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                                    const size_t pk1 = (n_pr * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                                    uint16_t e1[kNumPatterns], e2[kNumPatterns];
                                    uint32_t fr1[44], fr2[44];
                                    for (size_t pk = pk0; pk < pk1; ++pk) {
                                        const uint64_t idx = jp_order[(jp_cursor + pk) % jp_sz];
                                        const bool is_old = (cfg.tail_window > 0ULL && idx < N1 && idx < tail_start);
                                        if (is_old && cfg.old_weight <= 0.0f) continue;
                                        const Sample32& s1 = at_merged(idx);
                                        const Sample32& s2 = at_merged(idx + 1ULL);
                                        if (s1.root_q_q8 == s2.root_q_q8) continue;
                                        const int ply = std::clamp<int>(static_cast<int>(s1.ply), 0, EvalT::kNumPlies - 1);
                                        const int st_id = stage_of(ply);
                                        const uint8_t dp1 = static_cast<uint8_t>(std::clamp(bb::popcount(s1.P), 0, kSurplusStates - 1));
                                        const uint8_t dp2 = static_cast<uint8_t>(std::clamp(bb::popcount(s2.P), 0, kSurplusStates - 1));
                                        const uint8_t pa1 = kParityCanon[EvalT::quad_parity_mask(s1.P, s1.O)];
                                        const uint8_t po1 = EvalT::potmob_diff_idx(s1.P, s1.O);
                                        const uint8_t es1 = EvalT::edge_stab_diff_idx(s1.P, s1.O);
                                        const uint8_t pa2 = kParityCanon[EvalT::quad_parity_mask(s2.P, s2.O)];
                                        const uint8_t po2 = EvalT::potmob_diff_idx(s2.P, s2.O);
                                        const uint8_t es2 = EvalT::edge_stab_diff_idx(s2.P, s2.O);
                                        uint8_t mm1 = 0u, om1 = 0u, mm2 = 0u, om2 = 0u;
                                        if (use_mob) {
                                            mm1 = EvalT::mob_idx(bb::get_moves(s1.P, s1.O));
                                            om1 = EvalT::mob_idx(bb::get_moves(s1.O, s1.P));
                                            mm2 = EvalT::mob_idx(bb::get_moves(s2.P, s2.O));
                                            om2 = EvalT::mob_idx(bb::get_moves(s2.O, s2.P));
                                        }
                                        EvalT::extract_indices(s1.P, s1.O, e1);
                                        EvalT::extract_indices(s2.P, s2.O, e2);

                                        extract_ds_rows(e1, dp1, pa1, po1, es1, mm1, om1, fr1);
                                        extract_ds_rows(e2, dp2, pa2, po2, es2, mm2, om2, fr2);
                                        float S1[kRank], sc1[kRank];
                                        float S2[kRank], sc2[kRank];
                                        const float ds1 = forward_ds_only(st_id, fr1, mm1, om1, S1, sc1);
                                        const float ds2 = forward_ds_only(st_id, fr2, mm2, om2, S2, sc2);
                                        const float p1  = forward_joint_lin(st_id, e1, dp1, pa1, po1, es1) + ds1;
                                        const float p2  = forward_joint_lin(st_id, e2, dp2, pa2, po2, es2) + ds2;

                                        const float sg1 = ((s1.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0f : 1.0f;
                                        const float sg2 = ((s2.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0f : 1.0f;
                                        const float y_sign = (s1.root_q_q8 > s2.root_q_q8) ? 1.0f : -1.0f;
                                        float pw = cfg.fm_joint_pair_weight * ((ply >= 24 && ply <= 44) ? 1.5f : 1.0f);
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

                                        auto& jpout = jpg_st[static_cast<size_t>(st_id)];
                                        const bool same_cancels = (!cfg.use_rcr_pair && sg1 == sg2);
                                        if (!same_cancels) {
                                            jpout.push_back(JointLinGradRec{5u, 0u, gp1 + gp2});
                                        }
                                        if (dp1 != dp2) {
                                            jpout.push_back(JointLinGradRec{1u, static_cast<uint32_t>(dp1), gp1});
                                            jpout.push_back(JointLinGradRec{1u, static_cast<uint32_t>(dp2), gp2});
                                        } else if (!same_cancels) {
                                            jpout.push_back(JointLinGradRec{1u, static_cast<uint32_t>(dp1), gp1 + gp2});
                                        }
                                        if (pa1 != pa2) {
                                            jpout.push_back(JointLinGradRec{2u, static_cast<uint32_t>(pa1), gp1});
                                            jpout.push_back(JointLinGradRec{2u, static_cast<uint32_t>(pa2), gp2});
                                        } else if (!same_cancels) {
                                            jpout.push_back(JointLinGradRec{2u, static_cast<uint32_t>(pa1), gp1 + gp2});
                                        }
                                        if (po1 != po2) {
                                            jpout.push_back(JointLinGradRec{3u, static_cast<uint32_t>(po1), gp1});
                                            jpout.push_back(JointLinGradRec{3u, static_cast<uint32_t>(po2), gp2});
                                        } else if (!same_cancels) {
                                            jpout.push_back(JointLinGradRec{3u, static_cast<uint32_t>(po1), gp1 + gp2});
                                        }
                                        if (es1 != es2) {
                                            jpout.push_back(JointLinGradRec{4u, static_cast<uint32_t>(es1), gp1});
                                            jpout.push_back(JointLinGradRec{4u, static_cast<uint32_t>(es2), gp2});
                                        } else if (!same_cancels) {
                                            jpout.push_back(JointLinGradRec{4u, static_cast<uint32_t>(es1), gp1 + gp2});
                                        }
                                        for (int p = 0; p < kNumPatterns; ++p) {
                                            const uint32_t c1 = hmap.raw_to_canon[tbl.w_off[static_cast<size_t>(p)] + e1[p]];
                                            const uint32_t c2 = hmap.raw_to_canon[tbl.w_off[static_cast<size_t>(p)] + e2[p]];
                                            if (c1 != c2) {
                                                jpout.push_back(JointLinGradRec{0u, c1, gp1});
                                                jpout.push_back(JointLinGradRec{0u, c2, gp2});
                                            } else if (!same_cancels) {
                                                jpout.push_back(JointLinGradRec{0u, c1, gp1 + gp2});
                                            }
                                        }

                                        if (use_lin_mob) {
                                            auto& mpg_out = t_mob_pair_grads[static_cast<size_t>(tid)];
                                            const uint8_t st8 = static_cast<uint8_t>(st_id);
                                            const uint8_t md1 = static_cast<uint8_t>(64 + 32 + static_cast<int>(mm1) - static_cast<int>(om1));
                                            const uint8_t md2 = static_cast<uint8_t>(64 + 32 + static_cast<int>(mm2) - static_cast<int>(om2));
                                            if (mm1 != mm2) {
                                                mpg_out.push_back(DsMobGradRec{st8, mm1, gp1});
                                                mpg_out.push_back(DsMobGradRec{st8, mm2, gp2});
                                            } else if (!same_cancels) {
                                                mpg_out.push_back(DsMobGradRec{st8, mm1, gp1 + gp2});
                                            }
                                            if (om1 != om2) {
                                                mpg_out.push_back(DsMobGradRec{st8, static_cast<uint8_t>(32u + om1), gp1});
                                                mpg_out.push_back(DsMobGradRec{st8, static_cast<uint8_t>(32u + om2), gp2});
                                            } else if (!same_cancels) {
                                                mpg_out.push_back(DsMobGradRec{st8, static_cast<uint8_t>(32u + om1), gp1 + gp2});
                                            }
                                            if (md1 != md2) {
                                                mpg_out.push_back(DsMobGradRec{st8, md1, gp1});
                                                mpg_out.push_back(DsMobGradRec{st8, md2, gp2});
                                            } else if (!same_cancels) {
                                                mpg_out.push_back(DsMobGradRec{st8, md1, gp1 + gp2});
                                            }
                                        }

                                        DsL2GradAcc* l2_p = use_l2 ? &t_l2_acc[static_cast<size_t>(tid)] : nullptr;
                                        push_ds_backward(dpg_out, st_id, fr1, S1, gp1, nullptr, sc1, nullptr, l2_p);
                                        push_ds_backward(dpg_out, st_id, fr2, S2, gp2, nullptr, sc2, nullptr, l2_p);
                                    }
                                }
                            });

                            apply_ds_updates(lr_fm, bn,
                                             (n_pr > 0u) ? &t_ds_pair_grads : nullptr,
                                             (n_pr > 0u && use_lin_mob) ? &t_mob_pair_grads : nullptr);

                            trainer_pool->run([&](int tid) {
                                auto& sc = j_scratch[static_cast<size_t>(tid)];
                                for (int st = tid; st < n_stages; st += n_threads) {
                                    bool any_st = false;
                                    for (int t = 0; t < n_threads; ++t) {
                                        if (!t_jlin_grads[static_cast<size_t>(t)][static_cast<size_t>(st)].empty() ||
                                            (n_pr > 0u && !t_jlin_pair_grads[static_cast<size_t>(t)][static_cast<size_t>(st)].empty())) {
                                            any_st = true;
                                            break;
                                        }
                                    }
                                    if (!any_st) continue;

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
                        uint32_t frows[44];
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
                        if (use_pw) {
                            for (int j = 0; j < kRank / 2; ++j) {
                                ds_rows[row_wpair + static_cast<uint32_t>(st)].w[j] = 0.0f;
                            }
                        }
                        if (use_lin_mob) {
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
                            uint32_t frows[44]{};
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
                                for (int k = 0; k < 16; ++k) {
                                    const int fj = use_p10 ? EvalT::kP10OwnFrowIdx[static_cast<size_t>(k)] : k;
                                    v_inst[k] = ds_rows[frows[fj]].w;
                                }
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


            export_dual_screlu_table<kRank>(
                ctx, use_mob, use_lin_mob, use_pw, use_p10, use_l2, canon8_compact, c8_off,
                row_surplus, row_parity, row_potmob, row_estab,
                row_mymob, row_oppmob, row_wpos, row_wneg, row_bias, row_wpair,
                st_en, en_cnt, ds_rows, ds_lin_mob, ds_l2);
        }
    }

    void run_phase2_dispatch(TrainCtx& ctx) {
        if constexpr (EvalT::kPatternVer >= 3) {
            if (ctx.cfg.train_folded_fm && ctx.cfg.fm_epochs > 0 && !ctx.train_idx.empty()) {
                std::fprintf(stderr, "Warning: Folded-FM training removed in E53-Prep (inference preserved); skipping Phase 2-FM.\n");
            } else if (ctx.cfg.train_dual_screlu && ctx.cfg.fm_epochs > 0 && !ctx.train_idx.empty()) {
                if (ctx.cfg.ds_rank == 32) run_phase2_ds_train<32>(ctx);
                else                       run_phase2_ds_train<16>(ctx);
            }
        }
        ctx.has_built_nl = ctx.has_built_fm || ctx.has_built_ds;
    }
