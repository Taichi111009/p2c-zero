// Responsibility: Phase 1 P2-HPF hierarchical residual sparse mini-batch AdamW
// trainer with bounded PairRank / RCR ListCE and optional OLS unit-slope recalibration.

    void run_phase1_adamw(TrainCtx& ctx) {
        auto& cfg = ctx.cfg;
        auto& rep = ctx.rep;
        auto& pmap = ctx.pmap;
        auto& train_idx = ctx.train_idx;
        auto& recent_idx = ctx.recent_idx;
        auto& old_idx = ctx.old_idx;
        auto& val_idx = ctx.val_idx;
        auto& train_pairs = ctx.train_pairs;
        auto& val_pairs = ctx.val_pairs;
        auto& stages = ctx.stages;
        auto& glob_lvl = ctx.glob_lvl;
        auto& c6_lvls = ctx.c6_lvls;
        auto& mid22_lvls = ctx.mid22_lvls;
        auto& hier_folded = ctx.hier_folded;
        auto& trainer_pool = ctx.trainer_pool;
        auto& lifted_hmap = ctx.lifted_hmap;
        auto& val_cache = ctx.val_cache;
        auto& val_pair_cache = ctx.val_pair_cache;
        auto& ens_cache = ctx.ens_cache;
        auto& built_fm16 = ctx.built_fm16;
        auto& built_ds = ctx.built_ds;
        auto& built_ds32 = ctx.built_ds32;
        (void)rep; (void)val_cache; (void)val_pair_cache; (void)ens_cache;
        auto& has_built_fm = ctx.has_built_fm;
        auto& has_built_ds = ctx.has_built_ds;
        auto& has_built_nl = ctx.has_built_nl;
        const int n_stages = ctx.n_stages;
        const bool is_60 = ctx.is_60;
        const uint32_t P_STATES = ctx.P_STATES;
        const int n_threads = ctx.n_threads;
        const uint64_t N1 = ctx.N1;
        const uint64_t N12 = ctx.N12;
        const uint64_t N123 = ctx.N123;
        const uint64_t N1234 = ctx.N1234;
        const uint64_t N12345 = ctx.N12345;
        const uint64_t total_n = ctx.total_n;
        (void)built_fm16; (void)built_ds; (void)built_ds32;
        (void)has_built_fm; (void)has_built_ds; (void)has_built_nl;
        (void)recent_idx; (void)old_idx; (void)val_pairs; (void)lifted_hmap;
        (void)N1; (void)N12; (void)N123; (void)N1234; (void)N12345; (void)total_n;
        (void)P_STATES; (void)n_stages; (void)is_60; (void)n_threads;
        auto at_merged = [&](uint64_t gidx) -> const Sample32& { return ctx.at_merged(gidx); };
        auto ownership_at_merged = [&](uint64_t gidx) noexcept -> Ownership16 { return ctx.ownership_at_merged(gidx); };
        auto is_extra_idx  = [&](uint64_t gidx) noexcept -> bool { return ctx.is_extra_idx(gidx); };
        auto is_extra2_idx = [&](uint64_t gidx) noexcept -> bool { return ctx.is_extra2_idx(gidx); };
        auto is_extra3_idx = [&](uint64_t gidx) noexcept -> bool { return ctx.is_extra3_idx(gidx); };
        auto is_extra4_idx = [&](uint64_t gidx) noexcept -> bool { return ctx.is_extra4_idx(gidx); };
        auto is_dag_idx    = [&](uint64_t gidx) noexcept -> bool { return ctx.is_dag_idx(gidx); };
        auto stage_of      = [&](int ply) noexcept -> int { return ctx.stage_of(ply); };
        auto mid22_of      = [&](int st_id) noexcept -> int { return ctx.mid22_of(st_id); };
        auto coarse_of_st  = [&](int st_id) noexcept -> int { return ctx.coarse_of_st(st_id); };
        auto loss_grad_scalar = [&](int st_id, float pred, float target) noexcept -> float { return ctx.loss_grad_scalar(st_id, pred, target); };
        auto ds_uses_exact_mob = [&]() noexcept -> bool { return ctx.ds_uses_exact_mob(); };
        auto eval_built_fm_q3 = [&](int st_id, const uint16_t eff[kNumPatterns], uint8_t dp, uint8_t par_i, uint8_t pot_i, uint8_t est_i, uint8_t my_mob = 0u, uint8_t opp_mob = 0u) noexcept -> int32_t {
            return ctx.eval_built_fm_q3(st_id, eff, dp, par_i, pot_i, est_i, my_mob, opp_mob);
        };
        auto forward_hpf_linear = [&](int st_id, const uint16_t eff[kNumPatterns], float g_out[kNumGroups], int disc_p = 0, uint8_t par_idx = 0u, uint8_t pot_idx = 32u, uint8_t stab_idx = 16u) noexcept -> float {
            return ctx.forward_hpf_linear(st_id, eff, g_out, disc_p, par_idx, pot_idx, stab_idx);
        };
        (void)at_merged; (void)ownership_at_merged;
        (void)is_extra_idx; (void)is_extra2_idx; (void)is_extra3_idx; (void)is_extra4_idx; (void)is_dag_idx;
        (void)stage_of; (void)mid22_of; (void)coarse_of_st; (void)loss_grad_scalar;
        (void)ds_uses_exact_mob; (void)eval_built_fm_q3; (void)forward_hpf_linear;
        const auto& tbl = EvalT::tables();
        (void)tbl;
        auto adamw_update = [](float& param, float& m, float& v, uint32_t& step_cnt,
                               float grad, float lr, float wd, float clamp_abs) noexcept {
            adamw_update_lut(param, m, v, step_cnt, grad, lr, wd, clamp_abs);
        };

        auto build_epoch_order = [&](std::vector<uint64_t>& out_order) {
            ctx.build_epoch_order(out_order, rng_);
        };
        std::vector<uint64_t> order;
        const size_t step_sz = static_cast<size_t>(std::max(256, cfg.batch_size));
        const size_t batches_per_ep = (train_idx.size() + step_sz - 1u) / step_sz;
        const uint64_t tail_start = (cfg.tail_window > 0ULL && N1 > cfg.tail_window)
            ? (N1 - cfg.tail_window) : 0ULL;
        (void)tail_start;
        auto filter_and_weight_sample = [&](uint64_t idx, const Sample32& s, double& target_d, double& wt,
                                            double* out_hard_target = nullptr) noexcept -> bool {
            return ctx.filter_and_weight_sample(idx, s, target_d, wt, out_hard_target);
        };

        struct CompactSample {
            uint16_t local_canon[kNumPatterns];
            float    target;
            float    base_weight;
            uint8_t  stage;
            uint8_t  is_endgame; // bit 0: ply>=40, bit 1: is_recent
            uint8_t  disc_p;
            uint8_t  parity_idx;
            uint8_t  potmob_idx;
            uint8_t  estab_idx;
            uint8_t  pad[2];     // pad[0]: disc_o, pad[1]: raw quad_parity_mask
        };
        struct CompactPair {
            uint16_t local_canon[2][kNumPatterns];
            float    weight;
            float    dy_target; // E19-A: clamped teacher gap in discs [1.0, 6.0]
            int8_t   sgn[2];    // slot 0 = higher root_q_q8 (winner), slot 1 = loser
            uint8_t  stage;
            uint8_t  dp[2];
            uint8_t  par[2];
            uint8_t  pot[2];
            uint8_t  est[2];
            uint8_t  pad;
        };
        // Lifted D4-canonical map reused across Phase 1.5 QAT / Phase 2.5 Joint / Export
        std::vector<CompactSample>     lifted_samples;
        std::vector<size_t>            lifted_stage_off;
        std::vector<CompactPair>       lifted_pairs;
        std::vector<uint32_t>          lifted_child_obs_cnt;

        {
        // Phase E19-C: Persistent thread pool & low-memory 4T-parallel parameter-partitioned AdamW
        auto& pool = *trainer_pool;

        struct alignas(64) AlignedSurplusAcc {
            float    acc[kSurplusStates]{};
            uint32_t cnt[kSurplusStates]{};
        };
        struct alignas(64) AlignedGlobalAcc {
            float    par_acc[kParityStates]{};   uint32_t par_cnt[kParityStates]{};
            float    pot_acc[kPotMobStates]{};   uint32_t pot_cnt[kPotMobStates]{};
            float    est_acc[kEdgeStabStates]{}; uint32_t est_cnt[kEdgeStabStates]{};
        };
        struct AdamScratch {
            std::vector<float>    w_sum;
            std::vector<uint32_t> w_cnt;
            std::vector<float>    w_pair_sum;
            std::vector<uint32_t> w_pair_cnt;
            std::vector<float>    p_sum;
            std::vector<uint32_t> p_cnt;
            std::vector<float>    p_pair_sum;
            std::vector<uint32_t> p_pair_cnt;
            std::vector<uint32_t> touched_w;
            std::vector<uint32_t> touched_p;
            AlignedSurplusAcc     surp{};
            AlignedSurplusAcc     surp_pair{};
            AlignedGlobalAcc      glob{};
            AlignedGlobalAcc      glob_pair{};
        };
        std::vector<AdamScratch> t_adam_sc(static_cast<size_t>(n_threads));
        for (auto& sc : t_adam_sc) {
            sc.w_sum.assign(kTotalStates, 0.0f);
            sc.w_cnt.assign(kTotalStates, 0u);
            sc.w_pair_sum.assign(kTotalStates, 0.0f);
            sc.w_pair_cnt.assign(kTotalStates, 0u);
            sc.p_sum.assign(P_STATES, 0.0f);
            sc.p_cnt.assign(P_STATES, 0u);
            sc.p_pair_sum.assign(P_STATES, 0.0f);
            sc.p_pair_cnt.assign(P_STATES, 0u);
        }

        // Precomputed fast LUTs & reverse stage lists for stage -> mid22 / coarse6
        uint8_t mid22_of_lut[64]{};
        uint8_t coarse_of_lut[64]{};
        std::vector<int> all_stages_list;
        all_stages_list.reserve(static_cast<size_t>(n_stages));
        std::vector<std::vector<int>> c6_stages(kNumCoarse);
        std::vector<std::vector<int>> m22_stages(is_60 ? EvalT::kDefaultStages : 0);
        for (int st = 0; st < n_stages && st < 64; ++st) {
            mid22_of_lut[st]  = static_cast<uint8_t>(mid22_of(st));
            coarse_of_lut[st] = static_cast<uint8_t>(coarse_of_st(st));
            all_stages_list.push_back(st);
            c6_stages[coarse_of_lut[st]].push_back(st);
            if (is_60) m22_stages[mid22_of_lut[st]].push_back(st);
        }

        // 64B (16-float) aligned contiguous partitioning of Global-1 offsets across threads
        std::vector<uint32_t> gw_beg(static_cast<size_t>(n_threads), 0u), gw_end(static_cast<size_t>(n_threads), 0u);
        std::vector<uint32_t> gp_beg(static_cast<size_t>(n_threads), 0u), gp_end(static_cast<size_t>(n_threads), 0u);
        for (int t = 0; t < n_threads; ++t) {
            gw_beg[static_cast<size_t>(t)] = (t == 0)
                ? 0u
                : (static_cast<uint32_t>((static_cast<uint64_t>(kTotalStates) * static_cast<uint64_t>(t)) / static_cast<uint64_t>(n_threads)) & ~15u);
            gw_end[static_cast<size_t>(t)] = (t + 1 == n_threads)
                ? static_cast<uint32_t>(kTotalStates)
                : (static_cast<uint32_t>((static_cast<uint64_t>(kTotalStates) * static_cast<uint64_t>(t + 1)) / static_cast<uint64_t>(n_threads)) & ~15u);
            gp_beg[static_cast<size_t>(t)] = (t == 0)
                ? 0u
                : (static_cast<uint32_t>((static_cast<uint64_t>(P_STATES) * static_cast<uint64_t>(t)) / static_cast<uint64_t>(n_threads)) & ~15u);
            gp_end[static_cast<size_t>(t)] = (t + 1 == n_threads)
                ? P_STATES
                : (static_cast<uint32_t>((static_cast<uint64_t>(P_STATES) * static_cast<uint64_t>(t + 1)) / static_cast<uint64_t>(n_threads)) & ~15u);
        }

        // Pre-allocated stage-bucketed per-thread gradient & bias buffers reused across all epochs & batches
        struct GradRec { uint8_t st; uint8_t is_parent; uint32_t off; float g; };
        std::vector<std::vector<std::vector<GradRec>>> t_grads(
            static_cast<size_t>(n_threads), std::vector<std::vector<GradRec>>(static_cast<size_t>(n_stages)));
        std::vector<std::vector<std::vector<GradRec>>> t_pair_grads(
            static_cast<size_t>(n_threads), std::vector<std::vector<GradRec>>(static_cast<size_t>(n_stages)));
        std::vector<std::vector<double>>  t_bias(static_cast<size_t>(n_threads), std::vector<double>(static_cast<size_t>(n_stages), 0.0));
        std::vector<std::vector<uint32_t>> t_bcnt(static_cast<size_t>(n_threads), std::vector<uint32_t>(static_cast<size_t>(n_stages), 0u));
        std::vector<std::vector<double>>  t_pair_bias(static_cast<size_t>(n_threads), std::vector<double>(static_cast<size_t>(n_stages), 0.0));
        std::vector<std::vector<uint32_t>> t_pair_bcnt(static_cast<size_t>(n_threads), std::vector<uint32_t>(static_cast<size_t>(n_stages), 0u));

        // Compact 2-lane parity smoothing buffers (replaces full 60+22 stage snapshot copies)
        struct SmoothLaneBuf {
            std::vector<float> prev_w, cur_w, prev_p, cur_p;
            std::array<float, kSurplusStates>  prev_s{}, cur_s{};
            std::array<float, kParityStates>   prev_par{}, cur_par{};
            std::array<float, kPotMobStates>   prev_pot{}, cur_pot{};
            std::array<float, kEdgeStabStates> prev_est{}, cur_est{};
        };
        std::array<SmoothLaneBuf, 2> smooth_lanes;
        for (int par = 0; par < 2; ++par) {
            smooth_lanes[static_cast<size_t>(par)].prev_w.resize(kTotalStates);
            smooth_lanes[static_cast<size_t>(par)].cur_w.resize(kTotalStates);
            smooth_lanes[static_cast<size_t>(par)].prev_p.resize(P_STATES);
            smooth_lanes[static_cast<size_t>(par)].cur_p.resize(P_STATES);
        }

        std::vector<uint64_t> porder = train_pairs;
        size_t pair_cursor = 0;
        const size_t total_batches  = static_cast<size_t>(std::max(1, cfg.phase1_epochs)) * batches_per_ep;
        size_t global_batch = 0;
        const float fine_wd   = is_60 ? cfg.wd_fine60   : cfg.l2_reg;
        const float fine_p_wd = is_60 ? cfg.wd_p_fine60 : cfg.parent_l2_reg;

        for (int ep = 0; ep < cfg.phase1_epochs; ++ep) {
            build_epoch_order(order);
            if (!porder.empty()) std::shuffle(porder.begin(), porder.end(), rng_);
            pair_cursor = 0;

            for (size_t b0 = 0; b0 < order.size(); b0 += step_sz) {
                const size_t b1 = std::min(order.size(), b0 + step_sz);
                const size_t bn = b1 - b0;
                const double prog = static_cast<double>(global_batch) / static_cast<double>(std::max<size_t>(1, total_batches - 1));
                const float cos_f = static_cast<float>(0.5 * (1.0 + std::cos(3.14159265358979323846 * prog)));
                const float lr = cfg.p1_lr_end + (cfg.p1_lr_start - cfg.p1_lr_end) * cos_f;
                ++global_batch;

                const size_t n_pr = (cfg.pair_weight > 0.0f && !porder.empty())
                    ? std::min<size_t>(256u, porder.size()) : 0u;
                const size_t batch_pair_cursor = pair_cursor;

                // Phase A (pool.run #1): 4T Forward + 4T PairRank
                pool.run([&](int tid) {
                    const size_t s0 = b0 + (bn * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                    const size_t s1 = b0 + (bn * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                    auto& out_st = t_grads[static_cast<size_t>(tid)];
                    for (auto& v : out_st) v.clear();
                    auto& bg = t_bias[static_cast<size_t>(tid)];
                    auto& bc = t_bcnt[static_cast<size_t>(tid)];
                    std::fill(bg.begin(), bg.end(), 0.0);
                    std::fill(bc.begin(), bc.end(), 0u);

                    for (size_t i = s0; i < s1; ++i) {
                        const uint64_t gidx = order[i];
                        const Sample32& s = at_merged(gidx);
                        double target_d = 0.0, wt_d = 0.0;
                        if (!filter_and_weight_sample(gidx, s, target_d, wt_d)) continue;
                        const float wt = static_cast<float>(wt_d);
                        const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                        const int st_id = stage_of(ply);
                        const int dp = bb::popcount(s.P);
                        uint8_t par_i = 0u, pot_i = 32u, est_i = 16u;
                        if constexpr (kHasGlobalFeats) {
                            par_i = kParityCanon[EvalT::quad_parity_mask(s.P, s.O)];
                            pot_i = EvalT::potmob_diff_idx(s.P, s.O);
                            est_i = EvalT::edge_stab_diff_idx(s.P, s.O);
                        }
                        uint16_t eff[kNumPatterns];
                        EvalT::extract_indices(s.P, s.O, eff);
                        float g[kNumGroups];
                        const float pred = forward_hpf_linear(st_id, eff, g, dp, par_i, pot_i, est_i);
                        const float target_f = static_cast<float>(target_d);
                        const int bk = sample_ts_bound_kind(s);
                        if ((bk == 1 && pred >= target_f) || (bk == -1 && pred <= target_f)) continue;
                        const float g_val = wt * loss_grad_scalar(st_id, pred, target_f);
                        bg[static_cast<size_t>(st_id)] += static_cast<double>(g_val);
                        bc[static_cast<size_t>(st_id)] += 1u;
                        auto& out = out_st[static_cast<size_t>(st_id)];
                        if constexpr (kHasSurplus) {
                            out.push_back(GradRec{static_cast<uint8_t>(st_id), 2u, static_cast<uint32_t>(dp), g_val});
                        }
                        if constexpr (kHasGlobalFeats) {
                            out.push_back(GradRec{static_cast<uint8_t>(st_id), 3u, static_cast<uint32_t>(par_i), g_val});
                            out.push_back(GradRec{static_cast<uint8_t>(st_id), 4u, static_cast<uint32_t>(pot_i), g_val});
                            out.push_back(GradRec{static_cast<uint8_t>(st_id), 5u, static_cast<uint32_t>(est_i), g_val});
                        }
                        for (int p = 0; p < kNumPatterns; ++p) {
                            const uint16_t e = eff[p];
                            out.push_back(GradRec{static_cast<uint8_t>(st_id), 0u, tbl.w_off[static_cast<size_t>(p)] + e, g_val});
                            if (pmap.pat_has_p[static_cast<size_t>(p)]) {
                                const uint8_t ptid = pmap.pat_tid[static_cast<size_t>(p)];
                                out.push_back(GradRec{static_cast<uint8_t>(st_id), 1u,
                                                      pmap.pat_p_off[static_cast<size_t>(p)] + pmap.proj[ptid][e], g_val});
                            }
                        }
                    }

                    // PairRank auxiliary gradient on Sample32 pairs (4T partitioned, deterministic)
                    auto& pout_st = t_pair_grads[static_cast<size_t>(tid)];
                    for (auto& v : pout_st) v.clear();
                    auto& pbg = t_pair_bias[static_cast<size_t>(tid)];
                    auto& pbc = t_pair_bcnt[static_cast<size_t>(tid)];
                    std::fill(pbg.begin(), pbg.end(), 0.0);
                    std::fill(pbc.begin(), pbc.end(), 0u);
                    if (n_pr > 0u) {
                        const size_t pk0 = (n_pr * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                        const size_t pk1 = (n_pr * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                        const size_t psz = porder.size();
                        for (size_t k = pk0; k < pk1; ++k) {
                            const uint64_t idx = porder[(batch_pair_cursor + k) % psz];
                            const bool is_old = (cfg.tail_window > 0ULL && idx < N1 && idx < tail_start);
                            if (is_old && cfg.old_weight <= 0.0f) continue;
                            const Sample32& s1 = at_merged(idx);
                            const Sample32& s2 = at_merged(idx + 1ULL);
                            const int ply = std::clamp<int>(static_cast<int>(s1.ply), 0, EvalT::kNumPlies - 1);
                            const int st_id = stage_of(ply);
                            const int dp1 = bb::popcount(s1.P);
                            const int dp2 = bb::popcount(s2.P);
                            uint8_t pa1 = 0u, po1 = 32u, es1 = 16u, pa2 = 0u, po2 = 32u, es2 = 16u;
                            if constexpr (kHasGlobalFeats) {
                                pa1 = kParityCanon[EvalT::quad_parity_mask(s1.P, s1.O)]; po1 = EvalT::potmob_diff_idx(s1.P, s1.O); es1 = EvalT::edge_stab_diff_idx(s1.P, s1.O);
                                pa2 = kParityCanon[EvalT::quad_parity_mask(s2.P, s2.O)]; po2 = EvalT::potmob_diff_idx(s2.P, s2.O); es2 = EvalT::edge_stab_diff_idx(s2.P, s2.O);
                            }
                            uint16_t e1[kNumPatterns], e2[kNumPatterns];
                            EvalT::extract_indices(s1.P, s1.O, e1);
                            EvalT::extract_indices(s2.P, s2.O, e2);
                            float g1[kNumGroups], g2[kNumGroups];
                            const float p1 = forward_hpf_linear(st_id, e1, g1, dp1, pa1, po1, es1);
                            const float p2 = forward_hpf_linear(st_id, e2, g2, dp2, pa2, po2, es2);
                            const float sg1 = ((s1.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0f : 1.0f;
                            const float sg2 = ((s2.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0f : 1.0f;
                            float pw = cfg.pair_weight;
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
                            } else {
                                // L = log(1 + exp(-y_sign * (sg1*p1 - sg2*p2) * 0.5))
                                const float y_sign = (s1.root_q_q8 > s2.root_q_q8) ? 1.0f : -1.0f;
                                const float margin = y_sign * (sg1 * p1 - sg2 * p2) * 0.5f;
                                const float prob_err = 1.0f / (1.0f + std::exp(std::clamp(margin, -12.0f, 12.0f)));
                                // dL/dp1 = -0.5 * y_sign * sg1 * prob_err, dL/dp2 = +0.5 * y_sign * sg2 * prob_err
                                gp1 = -0.5f * pw * y_sign * sg1 * prob_err;
                                gp2 =  0.5f * pw * y_sign * sg2 * prob_err;
                            }
                            auto& pout = pout_st[static_cast<size_t>(st_id)];
                            const bool same_cancels = (!cfg.use_rcr_pair && sg1 == sg2);
                            if (!same_cancels) {
                                pbg[static_cast<size_t>(st_id)] += static_cast<double>(gp1 + gp2);
                                pbc[static_cast<size_t>(st_id)] += 1u;
                            }
                            if constexpr (kHasSurplus) {
                                if (dp1 != dp2) {
                                    pout.push_back(GradRec{static_cast<uint8_t>(st_id), 2u, static_cast<uint32_t>(dp1), gp1});
                                    pout.push_back(GradRec{static_cast<uint8_t>(st_id), 2u, static_cast<uint32_t>(dp2), gp2});
                                } else if (!same_cancels) {
                                    pout.push_back(GradRec{static_cast<uint8_t>(st_id), 2u, static_cast<uint32_t>(dp1), gp1 + gp2});
                                }
                            }
                            if constexpr (kHasGlobalFeats) {
                                if (pa1 != pa2) {
                                    pout.push_back(GradRec{static_cast<uint8_t>(st_id), 3u, static_cast<uint32_t>(pa1), gp1});
                                    pout.push_back(GradRec{static_cast<uint8_t>(st_id), 3u, static_cast<uint32_t>(pa2), gp2});
                                } else if (!same_cancels) {
                                    pout.push_back(GradRec{static_cast<uint8_t>(st_id), 3u, static_cast<uint32_t>(pa1), gp1 + gp2});
                                }
                                if (po1 != po2) {
                                    pout.push_back(GradRec{static_cast<uint8_t>(st_id), 4u, static_cast<uint32_t>(po1), gp1});
                                    pout.push_back(GradRec{static_cast<uint8_t>(st_id), 4u, static_cast<uint32_t>(po2), gp2});
                                } else if (!same_cancels) {
                                    pout.push_back(GradRec{static_cast<uint8_t>(st_id), 4u, static_cast<uint32_t>(po1), gp1 + gp2});
                                }
                                if (es1 != es2) {
                                    pout.push_back(GradRec{static_cast<uint8_t>(st_id), 5u, static_cast<uint32_t>(es1), gp1});
                                    pout.push_back(GradRec{static_cast<uint8_t>(st_id), 5u, static_cast<uint32_t>(es2), gp2});
                                } else if (!same_cancels) {
                                    pout.push_back(GradRec{static_cast<uint8_t>(st_id), 5u, static_cast<uint32_t>(es1), gp1 + gp2});
                                }
                            }
                            for (int p = 0; p < kNumPatterns; ++p) {
                                if (e1[p] != e2[p]) {
                                    pout.push_back(GradRec{static_cast<uint8_t>(st_id), 0u, tbl.w_off[static_cast<size_t>(p)] + e1[p], gp1});
                                    pout.push_back(GradRec{static_cast<uint8_t>(st_id), 0u, tbl.w_off[static_cast<size_t>(p)] + e2[p], gp2});
                                } else if (!same_cancels) {
                                    pout.push_back(GradRec{static_cast<uint8_t>(st_id), 0u, tbl.w_off[static_cast<size_t>(p)] + e1[p], gp1 + gp2});
                                }
                                if (pmap.pat_has_p[static_cast<size_t>(p)]) {
                                    const uint8_t ptid = pmap.pat_tid[static_cast<size_t>(p)];
                                    const uint32_t po1 = pmap.pat_p_off[static_cast<size_t>(p)] + pmap.proj[ptid][e1[p]];
                                    const uint32_t po2 = pmap.pat_p_off[static_cast<size_t>(p)] + pmap.proj[ptid][e2[p]];
                                    if (po1 != po2) {
                                        pout.push_back(GradRec{static_cast<uint8_t>(st_id), 1u, po1, gp1});
                                        pout.push_back(GradRec{static_cast<uint8_t>(st_id), 1u, po2, gp2});
                                    } else if (!same_cancels) {
                                        pout.push_back(GradRec{static_cast<uint8_t>(st_id), 1u, po1, gp1 + gp2});
                                    }
                                }
                            }
                        }
                    }
                });

                if (n_pr > 0u) {
                    pair_cursor = (pair_cursor + n_pr) % porder.size();
                }

                // Phase B (pool.run #2): 4T disjoint parameter-space aggregation + AdamW update
                // Strict bit-determinism: scan st in ascending order, t=0..n_threads-1 of t_grads[t][st], then t_pair_grads[t][st].
                pool.run([&](int tid) {
                    const uint32_t my_gw_b = gw_beg[static_cast<size_t>(tid)];
                    const uint32_t my_gw_e = gw_end[static_cast<size_t>(tid)];
                    const uint32_t my_gp_b = gp_beg[static_cast<size_t>(tid)];
                    const uint32_t my_gp_e = gp_end[static_cast<size_t>(tid)];
                    auto& sc = t_adam_sc[static_cast<size_t>(tid)];

                    auto accum_vec = [&](const std::vector<GradRec>& vec, bool filter_glob, bool do_surp_glob, bool is_pair) {
                        for (const auto& gr : vec) {
                            if (gr.is_parent == 0u) {
                                if (!filter_glob || (gr.off >= my_gw_b && gr.off < my_gw_e)) {
                                    if ((sc.w_cnt[gr.off] | sc.w_pair_cnt[gr.off]) == 0u) sc.touched_w.push_back(gr.off);
                                    if (is_pair) {
                                        sc.w_pair_sum[gr.off] += gr.g;
                                        sc.w_pair_cnt[gr.off] += 1u;
                                    } else {
                                        sc.w_sum[gr.off] += gr.g;
                                        sc.w_cnt[gr.off] += 1u;
                                    }
                                }
                            } else if (gr.is_parent == 1u) {
                                if (!filter_glob || (gr.off >= my_gp_b && gr.off < my_gp_e)) {
                                    if ((sc.p_cnt[gr.off] | sc.p_pair_cnt[gr.off]) == 0u) sc.touched_p.push_back(gr.off);
                                    if (is_pair) {
                                        sc.p_pair_sum[gr.off] += gr.g;
                                        sc.p_pair_cnt[gr.off] += 1u;
                                    } else {
                                        sc.p_sum[gr.off] += gr.g;
                                        sc.p_cnt[gr.off] += 1u;
                                    }
                                }
                            } else if (gr.is_parent == 2u) {
                                if constexpr (kHasSurplus) {
                                    if (do_surp_glob) {
                                        auto& sa = is_pair ? sc.surp_pair : sc.surp;
                                        sa.acc[gr.off] += gr.g;
                                        sa.cnt[gr.off] += 1u;
                                    }
                                }
                            } else if constexpr (kHasGlobalFeats) {
                                if (do_surp_glob) {
                                    auto& ga = is_pair ? sc.glob_pair : sc.glob;
                                    if (gr.is_parent == 3u)      { ga.par_acc[gr.off] += gr.g; ga.par_cnt[gr.off] += 1u; }
                                    else if (gr.is_parent == 4u) { ga.pot_acc[gr.off] += gr.g; ga.pot_cnt[gr.off] += 1u; }
                                    else                         { ga.est_acc[gr.off] += gr.g; ga.est_cnt[gr.off] += 1u; }
                                }
                            }
                        }
                    };

                    auto accum_stage_list = [&](const std::vector<int>& st_list, bool filter_glob, bool do_surp_glob) {
                        for (int st_i : st_list) {
                            for (int t = 0; t < n_threads; ++t) {
                                accum_vec(t_grads[static_cast<size_t>(t)][static_cast<size_t>(st_i)], filter_glob, do_surp_glob, false);
                            }
                        }
                        if (n_pr > 0u) {
                            for (int st_i : st_list) {
                                for (int t = 0; t < n_threads; ++t) {
                                    accum_vec(t_pair_grads[static_cast<size_t>(t)][static_cast<size_t>(st_i)], filter_glob, do_surp_glob, true);
                                }
                            }
                        }
                    };

                    auto apply_and_clear = [&](auto& lvl, float wd_w, float wd_p, bool do_surp_glob) {
                        for (uint32_t off : sc.touched_w) {
                            const uint32_t wc = sc.w_cnt[off];
                            const uint32_t pc = sc.w_pair_cnt[off];
                            const float g_avg = ((wc > 0u) ? (sc.w_sum[off] / static_cast<float>(wc)) : 0.0f)
                                              + ((pc > 0u) ? (sc.w_pair_sum[off] / static_cast<float>(pc)) : 0.0f);
                            sc.w_sum[off] = 0.0f; sc.w_cnt[off] = 0u;
                            sc.w_pair_sum[off] = 0.0f; sc.w_pair_cnt[off] = 0u;
                            adamw_update(lvl.w[off], lvl.w_m[off], lvl.w_v[off], lvl.w_step[off], g_avg, lr, wd_w, 24.0f);
                        }
                        sc.touched_w.clear();
                        for (uint32_t off : sc.touched_p) {
                            const uint32_t wc = sc.p_cnt[off];
                            const uint32_t pc = sc.p_pair_cnt[off];
                            const float g_avg = ((wc > 0u) ? (sc.p_sum[off] / static_cast<float>(wc)) : 0.0f)
                                              + ((pc > 0u) ? (sc.p_pair_sum[off] / static_cast<float>(pc)) : 0.0f);
                            sc.p_sum[off] = 0.0f; sc.p_cnt[off] = 0u;
                            sc.p_pair_sum[off] = 0.0f; sc.p_pair_cnt[off] = 0u;
                            adamw_update(lvl.pw[off], lvl.pw_m[off], lvl.pw_v[off], lvl.pw_step[off], g_avg, lr, wd_p, 24.0f);
                        }
                        sc.touched_p.clear();
                        if constexpr (kHasSurplus) {
                            if (do_surp_glob) {
                                for (size_t dp = 0; dp < kSurplusStates; ++dp) {
                                    const uint32_t s_c = sc.surp.cnt[dp];
                                    const uint32_t p_c = sc.surp_pair.cnt[dp];
                                    if ((s_c | p_c) == 0u) continue;
                                    const float g_avg = ((s_c > 0u) ? (sc.surp.acc[dp] / static_cast<float>(s_c)) : 0.0f)
                                                      + ((p_c > 0u) ? (sc.surp_pair.acc[dp] / static_cast<float>(p_c)) : 0.0f);
                                    sc.surp.acc[dp] = 0.0f; sc.surp.cnt[dp] = 0u;
                                    sc.surp_pair.acc[dp] = 0.0f; sc.surp_pair.cnt[dp] = 0u;
                                    adamw_update(lvl.surplus[dp], lvl.surplus_m[dp], lvl.surplus_v[dp], lvl.surplus_step[dp], g_avg, lr, wd_w, 24.0f);
                                }
                                if constexpr (kHasGlobalFeats) {
                                    for (size_t i = 0; i < kParityStates; ++i) {
                                        const uint32_t s_c = sc.glob.par_cnt[i];
                                        const uint32_t p_c = sc.glob_pair.par_cnt[i];
                                        if ((s_c | p_c) == 0u) continue;
                                        const float g_avg = ((s_c > 0u) ? (sc.glob.par_acc[i] / static_cast<float>(s_c)) : 0.0f)
                                                          + ((p_c > 0u) ? (sc.glob_pair.par_acc[i] / static_cast<float>(p_c)) : 0.0f);
                                        sc.glob.par_acc[i] = 0.0f; sc.glob.par_cnt[i] = 0u;
                                        sc.glob_pair.par_acc[i] = 0.0f; sc.glob_pair.par_cnt[i] = 0u;
                                        adamw_update(lvl.parity[i], lvl.parity_m[i], lvl.parity_v[i], lvl.parity_step[i], g_avg, lr, wd_w, 24.0f);
                                    }
                                    for (size_t i = 0; i < kPotMobStates; ++i) {
                                        const uint32_t s_c = sc.glob.pot_cnt[i];
                                        const uint32_t p_c = sc.glob_pair.pot_cnt[i];
                                        if ((s_c | p_c) == 0u) continue;
                                        const float g_avg = ((s_c > 0u) ? (sc.glob.pot_acc[i] / static_cast<float>(s_c)) : 0.0f)
                                                          + ((p_c > 0u) ? (sc.glob_pair.pot_acc[i] / static_cast<float>(p_c)) : 0.0f);
                                        sc.glob.pot_acc[i] = 0.0f; sc.glob.pot_cnt[i] = 0u;
                                        sc.glob_pair.pot_acc[i] = 0.0f; sc.glob_pair.pot_cnt[i] = 0u;
                                        adamw_update(lvl.potmob[i], lvl.potmob_m[i], lvl.potmob_v[i], lvl.potmob_step[i], g_avg, lr, wd_w, 24.0f);
                                    }
                                    for (size_t i = 0; i < kEdgeStabStates; ++i) {
                                        const uint32_t s_c = sc.glob.est_cnt[i];
                                        const uint32_t p_c = sc.glob_pair.est_cnt[i];
                                        if ((s_c | p_c) == 0u) continue;
                                        const float g_avg = ((s_c > 0u) ? (sc.glob.est_acc[i] / static_cast<float>(s_c)) : 0.0f)
                                                          + ((p_c > 0u) ? (sc.glob_pair.est_acc[i] / static_cast<float>(p_c)) : 0.0f);
                                        sc.glob.est_acc[i] = 0.0f; sc.glob.est_cnt[i] = 0u;
                                        sc.glob_pair.est_acc[i] = 0.0f; sc.glob_pair.est_cnt[i] = 0u;
                                        adamw_update(lvl.estab[i], lvl.estab_m[i], lvl.estab_v[i], lvl.estab_step[i], g_avg, lr, wd_w, 24.0f);
                                    }
                                }
                            }
                        }
                    };

                    // 1. Owned Global-1 slice
                    accum_stage_list(all_stages_list, true, (tid == 0));
                    apply_and_clear(glob_lvl, cfg.wd_glob, cfg.wd_p_glob, (tid == 0));

                    // 2. Owned Coarse-6 stages
                    for (int c = tid; c < kNumCoarse; c += n_threads) {
                        accum_stage_list(c6_stages[static_cast<size_t>(c)], false, true);
                        apply_and_clear(c6_lvls[static_cast<size_t>(c)], cfg.wd_c6, cfg.wd_p_c6, true);
                    }

                    // 3. Owned Mid-22 stages
                    if (is_60) {
                        for (int m = tid; m < EvalT::kDefaultStages; m += n_threads) {
                            accum_stage_list(m22_stages[static_cast<size_t>(m)], false, true);
                            apply_and_clear(mid22_lvls[static_cast<size_t>(m)], cfg.wd_mid22, cfg.wd_p_mid22, true);
                        }
                    }

                    // 4. Owned Fine stages (bias + weights)
                    std::vector<int> one_st(1, 0);
                    for (int st = tid; st < n_stages; st += n_threads) {
                        double gb = 0.0, pgb = 0.0;
                        uint32_t gc = 0u, pgc = 0u;
                        for (int t = 0; t < n_threads; ++t) {
                            gb  += t_bias[static_cast<size_t>(t)][static_cast<size_t>(st)];
                            gc  += t_bcnt[static_cast<size_t>(t)][static_cast<size_t>(st)];
                            pgb += t_pair_bias[static_cast<size_t>(t)][static_cast<size_t>(st)];
                            pgc += t_pair_bcnt[static_cast<size_t>(t)][static_cast<size_t>(st)];
                        }
                        if ((gc | pgc) > 0u) {
                            auto& S = stages[static_cast<size_t>(st)];
                            const double g_bias_avg = ((gc > 0u) ? (gb / static_cast<double>(gc)) : 0.0)
                                                    + ((pgc > 0u) ? (pgb / static_cast<double>(pgc)) : 0.0);
                            adamw_update(S.bias, S.bias_m, S.bias_v, S.bias_step,
                                         static_cast<float>(g_bias_avg), lr, 0.0f, 32.0f);
                        }
                        one_st[0] = st;
                        accum_stage_list(one_st, false, true);
                        apply_and_clear(stages[static_cast<size_t>(st)], fine_wd, fine_p_wd, true);
                    }
                });
            }

            // Same-parity adjacent stage smoothing using 2-lane in-place parity sweep (bit-identical, ~14 MiB)
            const float alpha_adj = is_60
                ? ((ep + 1 < cfg.phase1_epochs) ? 0.08f : 0.03f)
                : ((ep + 1 < cfg.phase1_epochs) ? 0.06f : 0.02f);
            const float alpha_m22 = (ep + 1 < cfg.phase1_epochs) ? 0.06f : 0.02f;
            auto smooth_parity_lane = [&](auto& lvls, int num_lvls, float alpha_s, int par) {
                auto& ln = smooth_lanes[static_cast<size_t>(par)];
                for (int st = par; st < num_lvls; st += 2) {
                    auto& S = lvls[static_cast<size_t>(st)];
                    const bool has_lo = (st >= 2);
                    const bool has_hi = (st + 2 < num_lvls);
                    std::copy(S.w.begin(), S.w.end(), ln.cur_w.begin());
                    std::copy(S.pw.begin(), S.pw.end(), ln.cur_p.begin());
                    if constexpr (kHasSurplus) ln.cur_s = S.surplus;
                    if constexpr (kHasGlobalFeats) {
                        ln.cur_par = S.parity;
                        ln.cur_pot = S.potmob;
                        ln.cur_est = S.estab;
                    }
                    if (has_lo || has_hi) {
                        const float inv_c = (has_lo && has_hi) ? 0.5f : 1.0f;
                        const auto& next_S = lvls[static_cast<size_t>(has_hi ? (st + 2) : st)];
                        for (int i = 0; i < kTotalStates; ++i) {
                            float nb = 0.0f;
                            if (has_lo) nb += ln.prev_w[static_cast<size_t>(i)];
                            if (has_hi) nb += next_S.w[static_cast<size_t>(i)];
                            S.w[static_cast<size_t>(i)] = (1.0f - alpha_s) * ln.cur_w[static_cast<size_t>(i)] + alpha_s * (nb * inv_c);
                        }
                        for (uint32_t i = 0; i < P_STATES; ++i) {
                            float nb = 0.0f;
                            if (has_lo) nb += ln.prev_p[i];
                            if (has_hi) nb += next_S.pw[i];
                            S.pw[i] = (1.0f - alpha_s) * ln.cur_p[i] + alpha_s * (nb * inv_c);
                        }
                        if constexpr (kHasSurplus) {
                            for (size_t i = 0; i < kSurplusStates; ++i) {
                                float nb = 0.0f;
                                if (has_lo) nb += ln.prev_s[i];
                                if (has_hi) nb += next_S.surplus[i];
                                S.surplus[i] = (1.0f - alpha_s) * ln.cur_s[i] + alpha_s * (nb * inv_c);
                            }
                        }
                        if constexpr (kHasGlobalFeats) {
                            for (size_t i = 0; i < kParityStates; ++i) {
                                float nb = 0.0f;
                                if (has_lo) nb += ln.prev_par[i];
                                if (has_hi) nb += next_S.parity[i];
                                S.parity[i] = (1.0f - alpha_s) * ln.cur_par[i] + alpha_s * (nb * inv_c);
                            }
                            for (size_t i = 0; i < kPotMobStates; ++i) {
                                float nb = 0.0f;
                                if (has_lo) nb += ln.prev_pot[i];
                                if (has_hi) nb += next_S.potmob[i];
                                S.potmob[i] = (1.0f - alpha_s) * ln.cur_pot[i] + alpha_s * (nb * inv_c);
                            }
                            for (size_t i = 0; i < kEdgeStabStates; ++i) {
                                float nb = 0.0f;
                                if (has_lo) nb += ln.prev_est[i];
                                if (has_hi) nb += next_S.estab[i];
                                S.estab[i] = (1.0f - alpha_s) * ln.cur_est[i] + alpha_s * (nb * inv_c);
                            }
                        }
                    }
                    ln.prev_w.swap(ln.cur_w);
                    ln.prev_p.swap(ln.cur_p);
                    if constexpr (kHasSurplus) ln.prev_s = ln.cur_s;
                    if constexpr (kHasGlobalFeats) {
                        ln.prev_par = ln.cur_par;
                        ln.prev_pot = ln.cur_pot;
                        ln.prev_est = ln.cur_est;
                    }
                }
            };
            pool.run([&](int tid) {
                for (int par = tid; par < 2; par += n_threads) {
                    smooth_parity_lane(stages, n_stages, alpha_adj, par);
                    if (is_60) smooth_parity_lane(mid22_lvls, EvalT::kDefaultStages, alpha_m22, par);
                }
            });
        }

        // Merge Global-1 + Coarse-6 (+ Mid-22) + Fine + P2-HPF parent weights into child tables (4T parallel)
        pool.run([&](int tid) {
            for (int st = tid; st < n_stages; st += n_threads) {
                auto& S = stages[static_cast<size_t>(st)];
                const int c6 = static_cast<int>(coarse_of_lut[st]);
                const auto& cl = c6_lvls[static_cast<size_t>(c6)];
                const int m22 = static_cast<int>(mid22_of_lut[st]);
                for (int i = 0; i < kTotalStates; ++i) {
                    float sum_w = S.w[static_cast<size_t>(i)] + glob_lvl.w[static_cast<size_t>(i)] + cl.w[static_cast<size_t>(i)];
                    if (is_60) sum_w += mid22_lvls[static_cast<size_t>(m22)].w[static_cast<size_t>(i)];
                    S.w[static_cast<size_t>(i)] = std::clamp(sum_w, -31.5f, 31.5f);
                }
                for (int type_id = 0; type_id < kNumTypes; ++type_id) {
                    if (!pmap.type_has_p[static_cast<size_t>(type_id)]) continue;
                    const auto& ts = tbl.types[static_cast<size_t>(type_id)];
                    const uint32_t poff = pmap.type_p_off[static_cast<size_t>(type_id)];
                    const auto& pr = pmap.proj[static_cast<size_t>(type_id)];
                    float* wp = S.w.data() + ts.w_offset;
                    for (uint32_t s = 0; s < ts.state_count; ++s) {
                        const uint32_t pi = poff + pr[s];
                        float psum = S.pw[pi] + glob_lvl.pw[pi] + cl.pw[pi];
                        if (is_60) psum += mid22_lvls[static_cast<size_t>(m22)].pw[pi];
                        wp[s] = std::clamp(wp[s] + psum, -31.5f, 31.5f);
                    }
                }
                if constexpr (kHasSurplus) {
                    for (size_t dp = 0; dp < kSurplusStates; ++dp) {
                        float ss_v = S.surplus[dp] + glob_lvl.surplus[dp] + cl.surplus[dp];
                        if (is_60) ss_v += mid22_lvls[static_cast<size_t>(m22)].surplus[dp];
                        S.surplus[dp] = std::clamp(ss_v, -31.5f, 31.5f);
                    }
                }
                if constexpr (kHasGlobalFeats) {
                    std::array<float, kParityStates> merged_par{};
                    for (size_t i = 0; i < kParityStates; ++i) {
                        const size_t ci = kParityCanon[i];
                        float v = S.parity[ci] + glob_lvl.parity[ci] + cl.parity[ci];
                        if (is_60) v += mid22_lvls[static_cast<size_t>(m22)].parity[ci];
                        merged_par[i] = std::clamp(v, -31.5f, 31.5f);
                    }
                    S.parity = merged_par;
                    for (size_t i = 0; i < kPotMobStates; ++i) {
                        float v = S.potmob[i] + glob_lvl.potmob[i] + cl.potmob[i];
                        if (is_60) v += mid22_lvls[static_cast<size_t>(m22)].potmob[i];
                        S.potmob[i] = std::clamp(v, -31.5f, 31.5f);
                    }
                    for (size_t i = 0; i < kEdgeStabStates; ++i) {
                        float v = S.estab[i] + glob_lvl.estab[i] + cl.estab[i];
                        if (is_60) v += mid22_lvls[static_cast<size_t>(m22)].estab[i];
                        S.estab[i] = std::clamp(v, -31.5f, 31.5f);
                    }
                }
                std::fill(S.pw.begin(), S.pw.end(), 0.0f);
            }
        });
        std::fill(glob_lvl.w.begin(), glob_lvl.w.end(), 0.0f);
        std::fill(glob_lvl.pw.begin(), glob_lvl.pw.end(), 0.0f);
        glob_lvl.surplus.fill(0.0f); glob_lvl.parity.fill(0.0f); glob_lvl.potmob.fill(0.0f); glob_lvl.estab.fill(0.0f);
        for (int c = 0; c < kNumCoarse; ++c) {
            std::fill(c6_lvls[static_cast<size_t>(c)].w.begin(), c6_lvls[static_cast<size_t>(c)].w.end(), 0.0f);
            std::fill(c6_lvls[static_cast<size_t>(c)].pw.begin(), c6_lvls[static_cast<size_t>(c)].pw.end(), 0.0f);
            c6_lvls[static_cast<size_t>(c)].surplus.fill(0.0f); c6_lvls[static_cast<size_t>(c)].parity.fill(0.0f); c6_lvls[static_cast<size_t>(c)].potmob.fill(0.0f); c6_lvls[static_cast<size_t>(c)].estab.fill(0.0f);
        }
        if (is_60) {
            for (int m = 0; m < EvalT::kDefaultStages; ++m) {
                std::fill(mid22_lvls[static_cast<size_t>(m)].w.begin(), mid22_lvls[static_cast<size_t>(m)].w.end(), 0.0f);
                std::fill(mid22_lvls[static_cast<size_t>(m)].pw.begin(), mid22_lvls[static_cast<size_t>(m)].pw.end(), 0.0f);
                mid22_lvls[static_cast<size_t>(m)].surplus.fill(0.0f); mid22_lvls[static_cast<size_t>(m)].parity.fill(0.0f); mid22_lvls[static_cast<size_t>(m)].potmob.fill(0.0f); mid22_lvls[static_cast<size_t>(m)].estab.fill(0.0f);
            }
        }
        hier_folded = true;

        // D4 symmetrize merged FP32 weights (4T parallel across stages)
        {
            uint32_t pow3_arr[11];
            pow3_arr[0] = 1;
            for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;
            for (int type_id = 0; type_id < kNumTypes; ++type_id) {
                const auto& ts = tbl.types[static_cast<size_t>(type_id)];
                if (ts.num_stab <= 1) continue;
                const int k = ts.num_cells;
                const uint32_t sc = ts.state_count;
                std::vector<uint8_t> digits(static_cast<size_t>(k), 0);
                std::vector<uint32_t> canon(sc);
                for (uint32_t s = 0; s < sc; ++s) {
                    uint32_t tmp = s;
                    for (int i = 0; i < k; ++i) { digits[static_cast<size_t>(i)] = static_cast<uint8_t>(tmp % 3u); tmp /= 3u; }
                    uint32_t c = s;
                    for (int si = 1; si < ts.num_stab; ++si) {
                        uint32_t ps = 0;
                        for (int i = 0; i < k; ++i) ps += static_cast<uint32_t>(digits[ts.stab_perms[si][i]]) * pow3_arr[i];
                        if (ps < c) c = ps;
                    }
                    canon[s] = c;
                }
                pool.run([&](int tid) {
                    std::vector<double> w_sum(sc, 0.0);
                    std::vector<uint32_t> w_cnt(sc, 0u);
                    for (int st = tid; st < n_stages; st += n_threads) {
                        float* wp = stages[static_cast<size_t>(st)].w.data() + ts.w_offset;
                        std::fill(w_sum.begin(), w_sum.end(), 0.0);
                        std::fill(w_cnt.begin(), w_cnt.end(), 0u);
                        for (uint32_t s = 0; s < sc; ++s) { w_sum[canon[s]] += wp[s]; w_cnt[canon[s]] += 1u; }
                        for (uint32_t s = 0; s < sc; ++s) wp[s] = static_cast<float>(w_sum[canon[s]] / w_cnt[canon[s]]);
                    }
                });
            }
        }

        // Per-stage unit-slope & bias recalibration on validation set (optional; default OFF in E15-A)
        if (cfg.apply_unit_slope) {
            struct SlStat { double sy=0, sp=0, spp=0, syp=0, n=0; };
            std::vector<SlStat> ss(static_cast<size_t>(n_stages));
            for (uint64_t idx : val_idx) {
                const Sample32& s = at_merged(idx);
                double y = 0.0;
                (void)compute_p2core_sample_weight_and_target(s, y, cfg.continuous_w_fin);
                const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                const int st_id = stage_of(ply);
                uint16_t eff[kNumPatterns];
                EvalT::extract_indices(s.P, s.O, eff);
                uint8_t pm = 0u, po = 32u, es = 16u;
                if constexpr (kHasGlobalFeats) {
                    pm = kParityCanon[EvalT::quad_parity_mask(s.P, s.O)];
                    po = EvalT::potmob_diff_idx(s.P, s.O);
                    es = EvalT::edge_stab_diff_idx(s.P, s.O);
                }
                float g[kNumGroups];
                const double p = static_cast<double>(forward_hpf_linear(st_id, eff, g, bb::popcount(s.P), pm, po, es));
                const double wg = 1.0;
                auto& a = ss[static_cast<size_t>(st_id)];
                a.sy += wg * y; a.sp += wg * p; a.spp += wg * p * p; a.syp += wg * y * p; a.n += wg;
            }
            for (int st_id = 0; st_id < n_stages; ++st_id) {
                const auto& a = ss[static_cast<size_t>(st_id)];
                if (a.n < 32.0) continue;
                const double my = a.sy / a.n, mp = a.sp / a.n;
                const double vp = a.spp / a.n - mp * mp;
                if (vp < 1.0) continue;
                const double slope = std::clamp((a.syp / a.n - my * mp) / vp, 0.85, 1.25);
                const double shift = my - slope * mp;
                auto& st = stages[static_cast<size_t>(st_id)];
                for (float& wv : st.w) wv = std::clamp(static_cast<float>(wv * slope), -31.5f, 31.5f);
                if constexpr (kHasSurplus) {
                    for (float& sv : st.surplus) sv = std::clamp(static_cast<float>(sv * slope), -31.5f, 31.5f);
                }
                if constexpr (kHasGlobalFeats) {
                    for (float& v : st.parity) v = std::clamp(static_cast<float>(v * slope), -31.5f, 31.5f);
                    for (float& v : st.potmob) v = std::clamp(static_cast<float>(v * slope), -31.5f, 31.5f);
                    for (float& v : st.estab)  v = std::clamp(static_cast<float>(v * slope), -31.5f, 31.5f);
                }
                st.bias = static_cast<float>(st.bias * slope + shift);
            }
        }
        }

        ctx.rep.phase1_val = evaluate_val_ctx(ctx, false, &ctx.p1_st_mae);
    }
