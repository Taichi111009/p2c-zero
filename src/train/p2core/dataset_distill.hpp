// Responsibility: Ring merging, P2-HPF parent projection build, deterministic 95/5 split,
// validation feature caching, multi-teacher GLS self-distillation, and evaluate_val().

    static P2CoreValReport evaluate_val_ctx(const TrainCtx& ctx, bool use_nl,
                                            std::vector<double>* per_stage_mae = nullptr) {
        (void)use_nl;
        const auto& val_cache = ctx.val_cache;
        const auto& val_pair_cache = ctx.val_pair_cache;
        const auto& val_idx = ctx.val_idx;
        auto& trainer_pool = ctx.trainer_pool;
        const int n_stages = ctx.n_stages;
        const int n_threads = ctx.n_threads;
        auto forward_hpf_linear = [&](int st_id, const uint16_t eff[kNumPatterns], float g_out[kNumGroups],
                                      int disc_p = 0, uint8_t par_idx = 0u, uint8_t pot_idx = 32u,
                                      uint8_t stab_idx = 16u) noexcept -> float {
            return ctx.forward_hpf_linear(st_id, eff, g_out, disc_p, par_idx, pot_idx, stab_idx);
        };
        auto evaluate_val = [&](bool /*u_nl*/, std::vector<double>* /*p_sm*/) -> P2CoreValReport {
            P2CoreValReport vr{};
            struct EvalAcc {
                double sum_abs = 0.0;
                double sum_sq  = 0.0;
                double mid_abs = 0.0;
                uint64_t mid_n = 0;
                uint64_t p_ok  = 0;
                uint64_t p_tot = 0;
                std::vector<double> st_abs;
                std::vector<uint64_t> st_n;
            };
            std::vector<EvalAcc> t_acc(static_cast<size_t>(n_threads));
            for (auto& a : t_acc) {
                a.st_abs.assign(static_cast<size_t>(n_stages), 0.0);
                a.st_n.assign(static_cast<size_t>(n_stages), 0u);
            }
            const size_t vc_n = val_cache.size();
            const size_t vp_n = val_pair_cache.size();
            trainer_pool->run([&](int tid) {
                auto& acc = t_acc[static_cast<size_t>(tid)];
                const size_t i0 = (vc_n * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                const size_t i1 = (vc_n * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                for (size_t i = i0; i < i1; ++i) {
                    const auto& vc = val_cache[i];
                    const int st_id = static_cast<int>(vc.stage);
                    float g[kNumGroups];
                    float pred = forward_hpf_linear(st_id, vc.eff, g, vc.dp, vc.pmask, vc.pot_i, vc.stab_i);
                    const double err = std::abs(static_cast<double>(pred) - vc.target);
                    acc.sum_abs += err;
                    acc.sum_sq  += err * err;
                    acc.st_abs[static_cast<size_t>(st_id)] += err;
                    acc.st_n[static_cast<size_t>(st_id)]   += 1ULL;
                    if (vc.ply >= 30u && vc.ply <= 39u) { acc.mid_abs += err; ++acc.mid_n; }
                }
                const size_t p0 = (vp_n * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                const size_t p1 = (vp_n * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                for (size_t i = p0; i < p1; ++i) {
                    const auto& vp = val_pair_cache[i];
                    const int st_id = static_cast<int>(vp.stage);
                    float g1[kNumGroups], g2[kNumGroups];
                    float p1v = forward_hpf_linear(st_id, vp.e1, g1, vp.dp1, vp.pm1, vp.po1, vp.es1);
                    float p2v = forward_hpf_linear(st_id, vp.e2, g2, vp.dp2, vp.pm2, vp.po2, vp.es2);
                    const double dv = static_cast<double>(vp.sg1) * p1v - static_cast<double>(vp.sg2) * p2v;
                    if ((vp.cmp > 0 && dv > 0.0) || (vp.cmp < 0 && dv < 0.0)) ++acc.p_ok;
                    ++acc.p_tot;
                }
            });

            double sum_abs = 0.0, sum_sq = 0.0, mid_abs = 0.0;
            uint64_t mid_n = 0, p_ok = 0, p_tot = 0;
            std::vector<double> st_abs(static_cast<size_t>(n_stages), 0.0);
            std::vector<uint64_t> st_n(static_cast<size_t>(n_stages), 0u);
            for (int t = 0; t < n_threads; ++t) {
                const auto& acc = t_acc[static_cast<size_t>(t)];
                sum_abs += acc.sum_abs;
                sum_sq  += acc.sum_sq;
                mid_abs += acc.mid_abs;
                mid_n   += acc.mid_n;
                p_ok    += acc.p_ok;
                p_tot   += acc.p_tot;
                for (int st = 0; st < n_stages; ++st) {
                    st_abs[static_cast<size_t>(st)] += acc.st_abs[static_cast<size_t>(st)];
                    st_n[static_cast<size_t>(st)]   += acc.st_n[static_cast<size_t>(st)];
                }
            }
            vr.count             = val_idx.size();
            vr.overall_mae_discs = sum_abs / static_cast<double>(vr.count);
            vr.overall_rmse      = std::sqrt(sum_sq / static_cast<double>(vr.count));
            vr.mid20_30_mae      = (mid_n > 0) ? (mid_abs / static_cast<double>(mid_n)) : 0.0;
            vr.pair_acc          = (p_tot > 0) ? (static_cast<double>(p_ok) / static_cast<double>(p_tot)) : 0.0;
            if (per_stage_mae) {
                per_stage_mae->assign(static_cast<size_t>(n_stages), 0.0);
                for (int st = 0; st < n_stages; ++st) {
                    (*per_stage_mae)[static_cast<size_t>(st)] =
                        (st_n[static_cast<size_t>(st)] > 0)
                        ? (st_abs[static_cast<size_t>(st)] / static_cast<double>(st_n[static_cast<size_t>(st)]))
                        : 0.0;
                }
            }
            return vr;
        };

        return evaluate_val(use_nl, per_stage_mae);
    }

    bool prepare_dataset_and_distill(TrainCtx& ctx) {
        auto& cfg = ctx.cfg;
        auto& rep = ctx.rep;
        auto& pmap = ctx.pmap;
        auto& train_idx = ctx.train_idx;
        auto& recent_idx = ctx.recent_idx;
        auto& old_idx = ctx.old_idx;
        auto& val_idx = ctx.val_idx;
        auto& train_pairs = ctx.train_pairs;
        auto& val_pairs = ctx.val_pairs;
        auto& ens_cache = ctx.ens_cache;
        auto at_merged = [&](uint64_t gidx) -> const Sample32& { return ctx.at_merged(gidx); };
        auto ownership_at_merged = [&](uint64_t gidx) noexcept -> Ownership16 { return ctx.ownership_at_merged(gidx); };
        auto is_extra_idx  = [&](uint64_t gidx) noexcept -> bool { return ctx.is_extra_idx(gidx); };
        auto is_extra2_idx = [&](uint64_t gidx) noexcept -> bool { return ctx.is_extra2_idx(gidx); };
        auto is_extra3_idx = [&](uint64_t gidx) noexcept -> bool { return ctx.is_extra3_idx(gidx); };
        auto is_extra4_idx = [&](uint64_t gidx) noexcept -> bool { return ctx.is_extra4_idx(gidx); };
        auto is_dag_idx    = [&](uint64_t gidx) noexcept -> bool { return ctx.is_dag_idx(gidx); };
        auto stage_of      = [&](int ply) noexcept -> int { return ctx.stage_of(ply); };
        const auto& tbl = EvalT::tables();

        ctx.N1 = ctx.ring.size();
        ctx.N2 = (ctx.extra_ring != nullptr) ? ctx.extra_ring->size() : 0ULL;
        ctx.start2 = (ctx.N2 > 0ULL && cfg.extra_tail_window > 0ULL && ctx.N2 > cfg.extra_tail_window)
            ? (ctx.N2 - cfg.extra_tail_window) : 0ULL;
        ctx.N2_eff = (ctx.N2 > ctx.start2) ? (ctx.N2 - ctx.start2) : 0ULL;
        ctx.N12 = ctx.N1 + ctx.N2_eff;

        ctx.N2b = (ctx.extra_ring2 != nullptr) ? ctx.extra_ring2->size() : 0ULL;
        ctx.start2b = (ctx.N2b > 0ULL && cfg.extra2_tail_window > 0ULL && ctx.N2b > cfg.extra2_tail_window)
            ? (ctx.N2b - cfg.extra2_tail_window) : 0ULL;
        ctx.N2b_eff = (ctx.N2b > ctx.start2b) ? (ctx.N2b - ctx.start2b) : 0ULL;
        ctx.N123 = ctx.N12 + ctx.N2b_eff;

        ctx.N2c = (ctx.extra_ring3 != nullptr) ? ctx.extra_ring3->size() : 0ULL;
        ctx.start2c = (ctx.N2c > 0ULL && cfg.extra3_tail_window > 0ULL && ctx.N2c > cfg.extra3_tail_window)
            ? (ctx.N2c - cfg.extra3_tail_window) : 0ULL;
        ctx.N2c_eff = (ctx.N2c > ctx.start2c) ? (ctx.N2c - ctx.start2c) : 0ULL;
        ctx.N1234 = ctx.N123 + ctx.N2c_eff;

        ctx.N2d = (ctx.extra_ring4 != nullptr) ? ctx.extra_ring4->size() : 0ULL;
        ctx.start2d = (ctx.N2d > 0ULL && cfg.extra4_tail_window > 0ULL && ctx.N2d > cfg.extra4_tail_window)
            ? (ctx.N2d - cfg.extra4_tail_window) : 0ULL;
        ctx.N2d_eff = (ctx.N2d > ctx.start2d) ? (ctx.N2d - ctx.start2d) : 0ULL;
        ctx.N12345 = ctx.N1234 + ctx.N2d_eff;

        ctx.N3 = (ctx.dag_ring != nullptr) ? ctx.dag_ring->size() : 0ULL;
        ctx.total_n = ctx.N12345 + ctx.N3;
        if (ctx.total_n < 16ULL) return false;
        const auto& ring = ctx.ring;
        const auto* extra_ring  = ctx.extra_ring;
        const auto* extra_ring2 = ctx.extra_ring2;
        const auto* extra_ring3 = ctx.extra_ring3;
        const auto* extra_ring4 = ctx.extra_ring4;
        const auto* dag_ring    = ctx.dag_ring;
        const uint64_t start2 = ctx.start2, start2b = ctx.start2b, start2c = ctx.start2c, start2d = ctx.start2d;
        const uint64_t N2_eff = ctx.N2_eff, N2b_eff = ctx.N2b_eff, N2c_eff = ctx.N2c_eff, N2d_eff = ctx.N2d_eff;
        const uint64_t N1 = ctx.N1, N12 = ctx.N12, N123 = ctx.N123, N1234 = ctx.N1234, N12345 = ctx.N12345, N3 = ctx.N3, total_n = ctx.total_n;
        (void)ring; (void)extra_ring; (void)extra_ring2; (void)extra_ring3; (void)extra_ring4; (void)dag_ring;
        (void)start2; (void)start2b; (void)start2c; (void)start2d;
        (void)N2_eff; (void)N2b_eff; (void)N2c_eff; (void)N2d_eff;
        (void)N1; (void)N12; (void)N123; (void)N1234; (void)N12345; (void)N3;

        {
            uint32_t pow3[11];
            pow3[0] = 1u;
            for (int i = 1; i <= 10; ++i) pow3[i] = pow3[i - 1] * 3u;

            uint32_t p_cur = 0u;
            for (int tid = 0; tid < kNumTypes; ++tid) {
                const auto& ts = tbl.types[static_cast<size_t>(tid)];
                if (ts.num_cells >= 9) {
                    pmap.type_has_p[static_cast<size_t>(tid)] = 1u;
                    pmap.type_p_off[static_cast<size_t>(tid)] = p_cur;
                    constexpr int pk = 8; // E15-A: all 9c/10c types project to D4-symmetric 8-cell parents
                    const uint32_t psc = pow3[pk];
                    pmap.type_p_cnt[static_cast<size_t>(tid)] = psc;
                    p_cur += psc;

                    const auto keep_pos = parent_keep_pos(tid);
                    auto& pr = pmap.proj[static_cast<size_t>(tid)];
                    pr.resize(ts.state_count);
                    uint8_t digs[10]{};
                    for (uint32_t s = 0; s < ts.state_count; ++s) {
                        uint32_t tmp = s;
                        for (int i = 0; i < ts.num_cells; ++i) {
                            digs[i] = static_cast<uint8_t>(tmp % 3u);
                            tmp /= 3u;
                        }
                        uint32_t ps = 0u;
                        for (int i = 0; i < pk; ++i) {
                            ps += static_cast<uint32_t>(digs[keep_pos[static_cast<size_t>(i)]]) * pow3[i];
                        }
                        pr[s] = static_cast<uint16_t>(ps);
                    }
                }
            }
            pmap.total_parent_states = p_cur;
            for (int p = 0; p < kNumPatterns; ++p) {
                const uint8_t tid = tbl.pats[static_cast<size_t>(p)].type_id;
                pmap.pat_tid[static_cast<size_t>(p)]   = tid;
                pmap.pat_has_p[static_cast<size_t>(p)] = pmap.type_has_p[tid];
                pmap.pat_p_off[static_cast<size_t>(p)] = pmap.type_p_off[tid];
            }
        }

        train_idx.reserve(static_cast<size_t>(total_n));
        val_idx.reserve(static_cast<size_t>(total_n / 18 + 64));
        ctx.n_stages = (cfg.num_stages == 60) ? 60 : EvalT::kDefaultStages;
        ctx.is_60    = (ctx.n_stages == 60);
        const int n_stages = ctx.n_stages;
        const bool is_60 = ctx.is_60;
        (void)is_60;
        const uint64_t recent_start = (cfg.recent_window > 0 && N12345 > cfg.recent_window)
            ? (N12345 - cfg.recent_window) : 0ULL;
        ctx.recent_start = recent_start;

        for (uint64_t i = 0; i < total_n; ++i) {
            const Sample32& s = at_merged(i);
            if (s.weight_q8 == 0u || (s.P == 0ULL && s.O == 0ULL)) continue;
            const bool from_extra  = is_extra_idx(i);
            const bool from_extra2 = is_extra2_idx(i);
            const bool from_extra3 = is_extra3_idx(i);
            const bool from_extra4 = is_extra4_idx(i);
            const bool from_dag    = is_dag_idx(i);
            const uint64_t phys = from_dag
                ? dag_ring->logical_to_physical(i - N12345)
                : (from_extra4
                    ? extra_ring4->logical_to_physical(start2d + (i - N1234))
                    : (from_extra3
                        ? extra_ring3->logical_to_physical(start2c + (i - N123))
                        : (from_extra2
                            ? extra_ring2->logical_to_physical(start2b + (i - N12))
                            : (from_extra
                                ? extra_ring->logical_to_physical(start2 + (i - N1))
                                : ring.logical_to_physical(i)))));
            const uint64_t ring_base = from_dag ? N12345 : (from_extra4 ? N1234 : (from_extra3 ? N123 : (from_extra2 ? N12 : (from_extra ? N1 : 0ULL))));
            const uint64_t ring_end  = from_dag ? total_n : (from_extra4 ? N12345 : (from_extra3 ? N1234 : (from_extra2 ? N123 : (from_extra ? N12 : N1))));
            const bool has_prev_in_ring = (i > ring_base);
            const bool has_next_in_ring = (i + 1ULL < ring_end);

            uint64_t split_P = s.P;
            uint64_t split_O = s.O;
            if (((phys & 1ULL) == 1ULL) && has_prev_in_ring &&
                ((s.flags & S32_PAIR_SECOND) != 0u) && s.pair_salt != 0u) {
                const Sample32& sp = at_merged(i - 1ULL);
                if (((sp.flags & S32_PAIR_FIRST) != 0u) &&
                    sp.weight_q8 > 0u && sp.pair_salt == s.pair_salt &&
                    sp.ply == s.ply && std::abs(static_cast<int>(sp.root_q_q8) - static_cast<int>(s.root_q_q8)) >= 256) {
                    split_P = sp.P;
                    split_O = sp.O;
                }
            }

            const uint64_t h = hash_board_d4_canonical(split_P, split_O);
            const int ts_bk = sample_ts_bound_kind(s);
            const bool is_val = (from_dag || ts_bk == 1 || ts_bk == -1) ? false : ((h % 20ULL) == 0ULL);
            const bool replace_by_dag = (!from_dag && N3 > 0ULL && cfg.dag_replace_ply > 0 &&
                                         static_cast<int>(s.ply) < cfg.dag_replace_ply);
            const bool skip_single = (from_extra && cfg.extra_skip_d4_leaves && ((s.flags & S32_IS_LEAF_RESEARCH) != 0u)) ||
                                     (from_extra2 && cfg.extra2_skip_d4_leaves && ((s.flags & S32_IS_LEAF_RESEARCH) != 0u)) ||
                                     (from_extra3 && cfg.extra3_skip_d4_leaves && ((s.flags & S32_IS_LEAF_RESEARCH) != 0u)) ||
                                     (from_extra4 && cfg.extra4_skip_d4_leaves && ((s.flags & S32_IS_LEAF_RESEARCH) != 0u)) ||
                                     (!is_val && replace_by_dag);
            if (!skip_single) {
                if (ownership_at_merged(i).valid()) ++rep.own_sample_count;
                if (is_val) {
                    val_idx.push_back(i);
                } else {
                    train_idx.push_back(i);
                    if (!from_dag && i >= recent_start) recent_idx.push_back(i);
                    else                                old_idx.push_back(i);
                }
            }
            // Detect valid Sample32Pair at even physical index within its own logical ring (never cross write_pos or ring boundary)
            const bool is_pair_head = ((phys & 1ULL) == 0ULL) && has_next_in_ring &&
                                      ((s.flags & S32_PAIR_FIRST) != 0u) && s.pair_salt != 0u;
            if (is_pair_head) {
                const Sample32& s2 = at_merged(i + 1ULL);
                if (((s2.flags & S32_PAIR_SECOND) != 0u) &&
                    s2.weight_q8 > 0u && s2.pair_salt == s.pair_salt &&
                    s.ply == s2.ply && std::abs(static_cast<int>(s.root_q_q8) - static_cast<int>(s2.root_q_q8)) >= 256) {
                    if (is_val) val_pairs.push_back(i);
                    else if (!replace_by_dag) train_pairs.push_back(i);
                }
            }
        }
        std::printf("TrainP2CoreData: primary=%llu extra=%llu (skip_d4=%d extra_w=%.2f) extra2=%llu (skip_d4=%d extra2_w=%.2f) extra3=%llu (skip_d4=%d extra3_w=%.2f) extra4=%llu (skip_d4=%d extra4_w=%.2f no_kd=%d) dag=%llu (dag_w=%.2f replace_ply=%d) train=%llu val=%llu pairs=%llu own=%llu\n",
                    static_cast<unsigned long long>(N1),
                    static_cast<unsigned long long>(N2_eff),
                    cfg.extra_skip_d4_leaves ? 1 : 0,
                    static_cast<double>(cfg.extra_weight),
                    static_cast<unsigned long long>(N2b_eff),
                    cfg.extra2_skip_d4_leaves ? 1 : 0,
                    static_cast<double>(cfg.extra2_weight),
                    static_cast<unsigned long long>(N2c_eff),
                    cfg.extra3_skip_d4_leaves ? 1 : 0,
                    static_cast<double>(cfg.extra3_weight),
                    static_cast<unsigned long long>(N2d_eff),
                    cfg.extra4_skip_d4_leaves ? 1 : 0,
                    static_cast<double>(cfg.extra4_weight),
                    cfg.extra4_skip_distill ? 1 : 0,
                    static_cast<unsigned long long>(N3),
                    static_cast<double>(cfg.dag_weight),
                    cfg.dag_replace_ply,
                    static_cast<unsigned long long>(train_idx.size()),
                    static_cast<unsigned long long>(val_idx.size()),
                    static_cast<unsigned long long>(train_pairs.size() + val_pairs.size()),
                    static_cast<unsigned long long>(rep.own_sample_count));
        if (train_idx.empty() || val_idx.empty()) return false;
        rep.train_count = train_idx.size();
        rep.val_count   = val_idx.size();

        // Float32 parameters + AdamW moments per stage

        ctx.P_STATES = pmap.total_parent_states;
        ctx.stages.reserve(static_cast<size_t>(n_stages));
        for (int st = 0; st < n_stages; ++st) ctx.stages.emplace_back(ctx.P_STATES, !cfg.use_pcg);
        ctx.glob_lvl = ResidualLevel(ctx.P_STATES, !cfg.use_pcg);
        if (!cfg.use_pcg) {
            ctx.c6_lvls.reserve(kNumCoarse);
            for (int c = 0; c < kNumCoarse; ++c) ctx.c6_lvls.emplace_back(ctx.P_STATES, true);
            if (is_60) {
                ctx.mid22_lvls.reserve(EvalT::kDefaultStages);
                for (int m = 0; m < EvalT::kDefaultStages; ++m) ctx.mid22_lvls.emplace_back(ctx.P_STATES, true);
            }
        }
        ctx.hier_folded = cfg.use_pcg;
        ctx.n_threads = std::max(1, cfg.num_threads);
        ctx.trainer_pool = std::make_unique<detail::LocalTrainerPool>(ctx.n_threads);
        const int n_threads = ctx.n_threads;
        auto& trainer_pool = ctx.trainer_pool;
        auto& val_cache = ctx.val_cache;
        auto& val_pair_cache = ctx.val_pair_cache;
        val_cache.resize(val_idx.size());
        const size_t vp_cache_lim = std::min<size_t>(val_pairs.size(), 20000u);
        val_pair_cache.resize(vp_cache_lim);
        trainer_pool->run([&](int tid) {
            const size_t i0 = (val_idx.size() * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
            const size_t i1 = (val_idx.size() * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
            for (size_t k = i0; k < i1; ++k) {
                const Sample32& s = at_merged(val_idx[k]);
                auto& vc = val_cache[k];
                double target = 0.0;
                (void)compute_p2core_sample_weight_and_target(s, target, cfg.continuous_w_fin);
                const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                vc.target = target;
                vc.ply    = static_cast<uint8_t>(ply);
                vc.stage  = static_cast<uint8_t>(stage_of(ply));
                EvalT::extract_indices(s.P, s.O, vc.eff);
                vc.dp   = static_cast<uint8_t>(bb::popcount(s.P));
                vc.do_c = static_cast<uint8_t>(bb::popcount(s.O));
                if constexpr (kHasGlobalFeats) {
                    vc.pmask  = EvalT::quad_parity_mask(s.P, s.O);
                    vc.pot_i  = EvalT::potmob_diff_idx(s.P, s.O);
                    vc.stab_i = EvalT::edge_stab_diff_idx(s.P, s.O);
                } else {
                    vc.pmask = 0u; vc.pot_i = 32u; vc.stab_i = 16u;
                }
                const bool is_close = (std::abs(target) <= 12.0) &&
                                      (s.depth_eff >= 10u || (s.flags & S32_ENDGAME_EXACT) != 0u) &&
                                      ((s.flags & S32_IS_LEAF_RESEARCH) == 0u);
                vc.is_close = is_close ? 1u : 0u;
                if constexpr (EvalT::kPatternVer >= 3) {
                    if ((cfg.train_dual_screlu || cfg.train_hybrid_v5) && cfg.ds_exact_mob) {
                        vc.my_mob  = EvalT::mob_idx(bb::get_moves(s.P, s.O));
                        vc.opp_mob = EvalT::mob_idx(bb::get_moves(s.O, s.P));
                    }
                }
            }
            const size_t p0 = (vp_cache_lim * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
            const size_t p1 = (vp_cache_lim * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
            for (size_t i = p0; i < p1; ++i) {
                const Sample32& s1 = at_merged(val_pairs[i]);
                const Sample32& s2 = at_merged(val_pairs[i] + 1ULL);
                auto& vp = val_pair_cache[i];
                const int ply = std::clamp<int>(static_cast<int>(s1.ply), 0, EvalT::kNumPlies - 1);
                vp.stage = static_cast<uint8_t>(stage_of(ply));
                EvalT::extract_indices(s1.P, s1.O, vp.e1);
                EvalT::extract_indices(s2.P, s2.O, vp.e2);
                vp.dp1 = static_cast<uint8_t>(bb::popcount(s1.P));
                vp.do1 = static_cast<uint8_t>(bb::popcount(s1.O));
                vp.dp2 = static_cast<uint8_t>(bb::popcount(s2.P));
                vp.do2 = static_cast<uint8_t>(bb::popcount(s2.O));
                if constexpr (kHasGlobalFeats) {
                    vp.pm1 = EvalT::quad_parity_mask(s1.P, s1.O); vp.po1 = EvalT::potmob_diff_idx(s1.P, s1.O); vp.es1 = EvalT::edge_stab_diff_idx(s1.P, s1.O);
                    vp.pm2 = EvalT::quad_parity_mask(s2.P, s2.O); vp.po2 = EvalT::potmob_diff_idx(s2.P, s2.O); vp.es2 = EvalT::edge_stab_diff_idx(s2.P, s2.O);
                } else {
                    vp.pm1 = vp.pm2 = 0u; vp.po1 = vp.po2 = 32u; vp.es1 = vp.es2 = 16u;
                }
                vp.sg1 = ((s1.flags & S32_ROOT_SIGN_NEG) != 0u) ? int8_t{-1} : int8_t{1};
                vp.sg2 = ((s2.flags & S32_ROOT_SIGN_NEG) != 0u) ? int8_t{-1} : int8_t{1};
                vp.cmp = (s1.root_q_q8 > s2.root_q_q8) ? int8_t{1} : ((s2.root_q_q8 > s1.root_q_q8) ? int8_t{-1} : int8_t{0});
            }
        });


        if constexpr (EvalT::kPatternVer >= 3) {
            if (!cfg.distill_teachers.empty()) {
                const size_t K = std::min<size_t>(cfg.distill_teachers.size(), 8u);
                std::vector<std::shared_ptr<typename EvalT::Weights>> t_weights;
                std::vector<EvalT> teachers;
                t_weights.reserve(K);
                teachers.reserve(K);
                for (size_t m = 0; m < K; ++m) {
                    auto w = std::make_shared<typename EvalT::Weights>();
                    if (!w->load(cfg.distill_teachers[m])) {
                        std::fprintf(stderr, "Error: failed to load distill teacher [%zu] '%s'\n",
                                     m, cfg.distill_teachers[m].c_str());
                        rep.saved = false;
                        return false;
                    }
                    t_weights.push_back(w);
                    teachers.emplace_back(w, true, false);
                }

                // 1) Fit 6-band GLS weights on val_cache (pure hard targets)
                struct GlsAcc {
                    double   E[6][8][8]{};
                    uint64_t N_b[6]{};
                    double   t_mae[8]{};
                    uint64_t mid_n = 0ULL;
                };
                std::vector<GlsAcc> t_gls(static_cast<size_t>(n_threads));
                trainer_pool->run([&](int tid) {
                    auto& acc = t_gls[static_cast<size_t>(tid)];
                    const size_t i0 = (val_cache.size() * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                    const size_t i1 = (val_cache.size() * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                    double err[8]{};
                    for (size_t k = i0; k < i1; ++k) {
                        const auto& vc = val_cache[k];
                        const Sample32& s = at_merged(val_idx[k]);
                        const int ply = static_cast<int>(vc.ply);
                        const int band = std::clamp<int>(ply / 10, 0, 5);
                        const bool is_mid = (ply < cfg.distill_max_ply);
                        for (size_t m = 0; m < K; ++m) {
                            const double pred = static_cast<double>(teachers[m].evaluate_stateless(s.P, s.O, ply).score) / 128.0;
                            err[m] = pred - vc.target;
                            if (is_mid) acc.t_mae[m] += std::abs(err[m]);
                        }
                        if (is_mid) ++acc.mid_n;
                        ++acc.N_b[band];
                        for (size_t a = 0; a < K; ++a) {
                            for (size_t c = 0; c < K; ++c) {
                                acc.E[band][a][c] += err[a] * err[c];
                            }
                        }
                    }
                });
                GlsAcc gls_tot{};
                for (int t = 0; t < n_threads; ++t) {
                    const auto& acc = t_gls[static_cast<size_t>(t)];
                    gls_tot.mid_n += acc.mid_n;
                    for (size_t m = 0; m < K; ++m) gls_tot.t_mae[m] += acc.t_mae[m];
                    for (int b = 0; b < 6; ++b) {
                        gls_tot.N_b[b] += acc.N_b[b];
                        for (size_t a = 0; a < K; ++a)
                            for (size_t c = 0; c < K; ++c)
                                gls_tot.E[b][a][c] += acc.E[b][a][c];
                    }
                }
                double w_gls[6][8]{};
                for (int b = 0; b < 6; ++b) {
                    if (gls_tot.N_b[b] < 64ULL) {
                        for (size_t m = 0; m < K; ++m) w_gls[b][m] = 1.0 / static_cast<double>(K);
                        continue;
                    }
                    double A[8][8]{}, rhs[8]{};
                    const double inv_nb = 1.0 / static_cast<double>(gls_tot.N_b[b]);
                    for (size_t a = 0; a < K; ++a) {
                        rhs[a] = 1.0;
                        for (size_t c = 0; c < K; ++c) {
                            A[a][c] = gls_tot.E[b][a][c] * inv_nb + ((a == c) ? 0.05 : 0.0);
                        }
                    }
                    bool singular = false;
                    for (size_t col = 0; col < K; ++col) {
                        size_t piv = col;
                        double max_v = std::abs(A[col][col]);
                        for (size_t r = col + 1; r < K; ++r) {
                            if (std::abs(A[r][col]) > max_v) { max_v = std::abs(A[r][col]); piv = r; }
                        }
                        if (max_v < 1e-12) { singular = true; break; }
                        if (piv != col) {
                            for (size_t c = col; c < K; ++c) std::swap(A[col][c], A[piv][c]);
                            std::swap(rhs[col], rhs[piv]);
                        }
                        const double diag = A[col][col];
                        for (size_t r = col + 1; r < K; ++r) {
                            const double f = A[r][col] / diag;
                            for (size_t c = col; c < K; ++c) A[r][c] -= f * A[col][c];
                            rhs[r] -= f * rhs[col];
                        }
                    }
                    double x[8]{};
                    if (!singular) {
                        for (int r = static_cast<int>(K) - 1; r >= 0; --r) {
                            double s_v = rhs[r];
                            for (size_t c = static_cast<size_t>(r) + 1; c < K; ++c) s_v -= A[r][c] * x[c];
                            x[r] = s_v / A[r][r];
                        }
                    }
                    double sum_w = 0.0;
                    for (size_t m = 0; m < K; ++m) {
                        w_gls[b][m] = (!singular && std::isfinite(x[m])) ? std::max(0.0, x[m]) : 0.0;
                        sum_w += w_gls[b][m];
                    }
                    if (sum_w <= 1e-12) {
                        for (size_t m = 0; m < K; ++m) w_gls[b][m] = 1.0 / static_cast<double>(K);
                    } else {
                        for (size_t m = 0; m < K; ++m) w_gls[b][m] /= sum_w;
                    }
                }
                std::vector<double> t_ens_mae(static_cast<size_t>(n_threads), 0.0);
                trainer_pool->run([&](int tid) {
                    double s_abs = 0.0;
                    const size_t i0 = (val_cache.size() * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                    const size_t i1 = (val_cache.size() * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                    for (size_t k = i0; k < i1; ++k) {
                        const auto& vc = val_cache[k];
                        const int ply = static_cast<int>(vc.ply);
                        if (ply >= cfg.distill_max_ply) continue;
                        const Sample32& s = at_merged(val_idx[k]);
                        const int band = std::clamp<int>(ply / 10, 0, 5);
                        double mu = 0.0;
                        for (size_t m = 0; m < K; ++m) {
                            mu += w_gls[band][m] * (static_cast<double>(teachers[m].evaluate_stateless(s.P, s.O, ply).score) / 128.0);
                        }
                        s_abs += std::abs(mu - vc.target);
                    }
                    t_ens_mae[static_cast<size_t>(tid)] = s_abs;
                });
                double ens_mae_sum = 0.0;
                for (double v : t_ens_mae) ens_mae_sum += v;
                const double ens_mae = (gls_tot.mid_n > 0ULL) ? (ens_mae_sum / static_cast<double>(gls_tot.mid_n)) : 0.0;
                std::printf("DistillGLS: K=%zu val_mid_n=%llu | TeacherMAE=[",
                            K, static_cast<unsigned long long>(gls_tot.mid_n));
                for (size_t m = 0; m < K; ++m) {
                    const double tm = (gls_tot.mid_n > 0ULL) ? (gls_tot.t_mae[m] / static_cast<double>(gls_tot.mid_n)) : 0.0;
                    std::printf("%s%.4f", (m > 0 ? "," : ""), tm);
                }
                std::printf("] -> EnsMAE=%.4f | band_w(bk=2)=[", ens_mae);
                for (size_t m = 0; m < K; ++m) {
                    std::printf("%s%.3f", (m > 0 ? "," : ""), w_gls[2][m]);
                }
                std::printf("]\n");

                // 2) Populate 4B/pos ensemble cache for ply < distill_max_ply (4T parallel)
                ens_cache.assign(static_cast<size_t>(total_n), EnsTarget4{});
                trainer_pool->run([&](int tid) {
                    const uint64_t g0 = (total_n * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(n_threads);
                    const uint64_t g1 = (total_n * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(n_threads);
                    double preds[8]{};
                    for (uint64_t gidx = g0; gidx < g1; ++gidx) {
                        const Sample32& s = at_merged(gidx);
                        if (s.weight_q8 == 0u || (s.P | s.O) == 0ULL ||
                            static_cast<int>(s.ply) >= cfg.distill_max_ply) {
                            continue;
                        }
                        const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                        const int band = std::clamp<int>(ply / 10, 0, 5);
                        double mu = 0.0;
                        for (size_t m = 0; m < K; ++m) {
                            preds[m] = static_cast<double>(teachers[m].evaluate_stateless(s.P, s.O, ply).score) / 128.0;
                            mu += w_gls[band][m] * preds[m];
                        }
                        double var = 0.0;
                        for (size_t m = 0; m < K; ++m) {
                            const double d = preds[m] - mu;
                            var += w_gls[band][m] * d * d;
                        }
                        const double sd = std::sqrt(std::max(0.0, var));
                        EnsTarget4 et{};
                        et.mean_q8 = static_cast<int16_t>(std::clamp<long>(std::lround(mu * 256.0), -16384L, 16384L));
                        et.std_q8  = static_cast<uint16_t>(std::clamp<long>(std::lround(sd * 256.0), 0L, 16384L));
                        ens_cache[static_cast<size_t>(gidx)] = et;
                    }
                });
                // Teacher Weights & EvalT vectors released immediately here at block exit
            }
        }

        return true;
    }
