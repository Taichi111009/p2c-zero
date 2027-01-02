// Responsibility: Phase 2 Dual-SCReLU (H=16/H=32) state structs, feature extraction,
// sparse AdamW loop, and Phase 2.5 LP-FT Joint fine-tuning.

    template <int kRank, typename DsRowsVec, typename DsMobVec, typename DsL2Vec>
    void export_dual_screlu_table(
        TrainCtx& ctx,
        bool use_mob, bool use_lin_mob, bool use_pw, bool use_p10, bool use_l2,
        const std::array<std::vector<uint16_t>, EvalT::kFmNumTypes>& canon8_compact,
        const std::array<uint32_t, EvalT::kFmNumTypes>& c8_off,
        uint32_t row_surplus, uint32_t row_parity, uint32_t row_potmob, uint32_t row_estab,
        uint32_t row_mymob, uint32_t row_oppmob, uint32_t row_wpos, uint32_t row_wneg, uint32_t row_bias,
        uint32_t row_wpair,
        const std::vector<uint8_t>& st_en,
        int en_cnt,
        DsRowsVec& ds_rows,
        DsMobVec& ds_lin_mob,
        const DsL2Vec& ds_l2) {
        if (en_cnt <= 0) return;
        constexpr int kFmTypes = EvalT::kFmNumTypes;
        const int n_stages = ctx.n_stages;
        auto q_v = [](float x) noexcept -> int8_t {
            return static_cast<int8_t>(std::clamp<long>(
                std::lround(static_cast<double>(x) * EvalT::kFmScaleV), -127L, 127L));
        };
        auto fill_common = [&](auto& ds) {
            ds.enabled       = 1u;
            ds.use_exact_mob = use_mob ? 1u : 0u;
            ds.use_pairwise  = use_pw ? 1u : 0u;
            for (int st = 0; st < n_stages; ++st) ds.stage_enabled[st] = st_en[static_cast<size_t>(st)];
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
                if (use_pw) {
                    for (int j = 0; j < kRank / 2; ++j) {
                        sd.w_pair[j] = static_cast<int16_t>(std::clamp<long>(
                            std::lround(static_cast<double>(ds_rows[row_wpair + static_cast<uint32_t>(st)].w[j]) * EvalT::kFmScaleAlpha),
                            -4096L, 4096L));
                    }
                }
                if (use_lin_mob) {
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
        };
        if constexpr (EvalT::kPatternVer == 3 && kRank == 32) {
            if (use_p10) {
                auto ds_ptr = std::make_unique<typename EvalT::DualScreluP10Table>();
                auto& ds = *ds_ptr;
                fill_common(ds);
                for (uint32_t r = 0u; r < static_cast<uint32_t>(EvalT::kP10TotalPatStates); ++r) {
                    for (int f = 0; f < 32; ++f) ds.v_pat[r][f] = q_v(ds_rows[r].w[f]);
                }
                EvalT::symmetrize_dual_screlu_p10(ds);
                ctx.built_ds_p10 = std::move(ds_ptr);
                ctx.has_built_ds = true;
                return;
            }
        }
        (void)use_p10;
        using DsTableT = std::conditional_t<kRank == 32,
                                            typename EvalT::DualScreluTable32,
                                            typename EvalT::DualScreluTable>;
        auto ds_ptr = std::make_unique<DsTableT>();
        auto& ds = *ds_ptr;
        fill_common(ds);
        for (int ft = 0; ft < kFmTypes; ++ft) {
            for (int s = 0; s < EvalT::kFmStatesPerType; ++s) {
                const uint32_t r = c8_off[static_cast<size_t>(ft)] + canon8_compact[static_cast<size_t>(ft)][static_cast<size_t>(s)];
                for (int f = 0; f < kRank; ++f) ds.v_pat[ft][s][f] = q_v(ds_rows[r].w[f]);
            }
        }
        EvalT::symmetrize_dual_screlu(ds);
        if constexpr (kRank == 32) {
            ctx.built_ds32 = std::move(ds_ptr);
            if constexpr (EvalT::kPatternVer == 3) {
                if (use_l2 && !ds_l2.empty()) {
                    auto l2_ptr = std::make_unique<typename EvalT::DualScreluL2Table>();
                    l2_ptr->enabled = 1u;
                    for (int st = 0; st < n_stages; ++st) {
                        if (st_en[static_cast<size_t>(st)] == 0u) continue;
                        const auto& src = ds_l2[static_cast<size_t>(st)];
                        auto& dst = l2_ptr->stages[st];
                        for (int j = 0; j < EvalT::kDsL2Dim; ++j) {
                            for (int i = 0; i < 64; ++i) {
                                dst.w1[j][i] = static_cast<int8_t>(std::clamp<long>(
                                    std::lround(static_cast<double>(src.w1[j][i]) * 64.0), -127L, 127L));
                            }
                            dst.b1[j] = static_cast<int32_t>(std::clamp<long>(
                                std::lround(static_cast<double>(src.b1[j]) * 8192.0), -131072L, 131072L));
                            dst.w2[j] = static_cast<int16_t>(std::clamp<long>(
                                std::lround(static_cast<double>(src.w2[j]) * 1024.0), -4096L, 4096L));
                        }
                    }
                    ctx.built_ds_l2 = std::move(l2_ptr);
                }
            }
        } else {
            ctx.built_ds = std::move(ds_ptr);
        }
        (void)use_l2; (void)ds_l2;
        ctx.has_built_ds = true;
    }

    template <int kRank>
    void run_phase2_ds_train(TrainCtx& ctx) {
        if constexpr (EvalT::kPatternVer >= 3) {
            constexpr int kHDim    = 2 * kRank;
            constexpr int kFmTypes = EvalT::kFmNumTypes;
        auto& cfg = ctx.cfg;
        auto& rep = ctx.rep;
        auto& pmap = ctx.pmap;
        auto& train_idx = ctx.train_idx;
        auto& val_idx = ctx.val_idx;
        auto& train_pairs = ctx.train_pairs;
        auto& stages = ctx.stages;
        (void)stages;
        auto adamw_update = [](float& param, float& m, float& v, uint32_t& step_cnt,
                               float grad, float lr, float wd, float clamp_abs) noexcept {
            adamw_update_lut(param, m, v, step_cnt, grad, lr, wd, clamp_abs);
        };
        (void)adamw_update;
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
                const bool use_mob     = cfg.ds_exact_mob;
                const float mob_lim    = std::clamp(cfg.ds_lin_mob_max, 0.0f, 31.5f);
                const bool use_lin_mob = use_mob && (mob_lim > 0.0f);
                const bool use_pw      = cfg.ds_pairwise;
                const bool use_p10     = (EvalT::kPatternVer == 3 && kRank == 32 && cfg.ds_p10);
                const bool use_pat8    = (!use_p10 && EvalT::kPatternVer == 3 && kRank == 32 && cfg.ds_pat8);
                const bool use_l2      = (!use_p10 && kRank == 32 && cfg.ds_l2);
                const int  n_pat_rows  = use_p10 ? EvalT::kP10NumInsts : (use_pat8 ? 28 : 16);
                const int  n_frows     = n_pat_rows + 4 + (use_mob ? 2 : 0);

                const auto& canon8_raw = EvalT::fm_canon8_tables();
                std::array<std::vector<uint16_t>, kFmTypes> canon8_compact;
                std::array<uint32_t, kFmTypes> c8_off{};
                uint32_t total_pat_canon = 0u;
                if (use_p10) {
                    total_pat_canon = static_cast<uint32_t>(EvalT::kP10TotalPatStates);
                } else {
                    for (int ft = 0; ft < kFmTypes; ++ft) {
                        canon8_compact[static_cast<size_t>(ft)].assign(
                            static_cast<size_t>(EvalT::kFmStatesPerType), 0u);
                        std::vector<int32_t> remap(static_cast<size_t>(EvalT::kFmStatesPerType), -1);
                        uint32_t cnt_c = 0u;
                        for (int s = 0; s < EvalT::kFmStatesPerType; ++s) {
                            const uint16_t c = canon8_raw[static_cast<size_t>(ft)][static_cast<size_t>(s)];
                            if (remap[c] < 0) remap[c] = static_cast<int32_t>(cnt_c++);
                            canon8_compact[static_cast<size_t>(ft)][static_cast<size_t>(s)] =
                                static_cast<uint16_t>(remap[c]);
                        }
                        c8_off[static_cast<size_t>(ft)] = total_pat_canon;
                        total_pat_canon += cnt_c;
                    }
                }
                constexpr int kExtTypes = EvalT::kDsExtNumTypes;
                std::array<std::vector<uint16_t>, kExtTypes> ext_compact;
                std::array<uint32_t, kExtTypes> ext_off{};
                if (use_pat8) {
                    const auto& ext_raw = EvalT::ds_ext_canon8_tables();
                    for (int et = 0; et < kExtTypes; ++et) {
                        ext_compact[static_cast<size_t>(et)].assign(
                            static_cast<size_t>(EvalT::kFmStatesPerType), 0u);
                        std::vector<int32_t> remap(static_cast<size_t>(EvalT::kFmStatesPerType), -1);
                        uint32_t cnt_c = 0u;
                        for (int s = 0; s < EvalT::kFmStatesPerType; ++s) {
                            const uint16_t c = ext_raw[static_cast<size_t>(et)][static_cast<size_t>(s)];
                            if (remap[c] < 0) remap[c] = static_cast<int32_t>(cnt_c++);
                            ext_compact[static_cast<size_t>(et)][static_cast<size_t>(s)] =
                                static_cast<uint16_t>(remap[c]);
                        }
                        ext_off[static_cast<size_t>(et)] = total_pat_canon;
                        total_pat_canon += cnt_c;
                    }
                }
                const uint32_t row_surplus = total_pat_canon;
                const uint32_t row_parity  = row_surplus + static_cast<uint32_t>(kSurplusStates);
                const uint32_t row_potmob  = row_parity  + static_cast<uint32_t>(kParityStates);
                const uint32_t row_estab   = row_potmob  + static_cast<uint32_t>(kPotMobStates);
                const uint32_t row_mymob   = row_estab   + static_cast<uint32_t>(kEdgeStabStates);
                const uint32_t row_oppmob  = row_mymob   + (use_mob ? static_cast<uint32_t>(EvalT::kMobStates) : 0u);
                const uint32_t row_wpos    = row_oppmob  + (use_mob ? static_cast<uint32_t>(EvalT::kMobStates) : 0u);
                const uint32_t row_wneg    = row_wpos    + static_cast<uint32_t>(n_stages);
                const uint32_t row_bias    = row_wneg    + static_cast<uint32_t>(n_stages);
                const uint32_t row_wpair   = row_bias    + static_cast<uint32_t>(n_stages);
                const uint32_t total_rows  = row_wpair   + (use_pw ? static_cast<uint32_t>(n_stages) : 0u);

                struct alignas(64) DsRow {
                    float    w[kRank]{};
                    float    m[kRank]{};
                    float    v[kRank]{};
                    uint32_t step = 0u;
                };
                std::vector<DsRow> ds_rows(total_rows);
                {
                    uint64_t rng_st = cfg.seed ^ 0xE32A417A9C135721ULL;
                    auto next_u64 = [&]() noexcept -> uint64_t {
                        uint64_t z = (rng_st += 0x9E3779B97F4A7C15ULL);
                        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                        return z ^ (z >> 31);
                    };
                    const double init_std = (kRank == 32)
                        ? (use_p10 ? (0.05 / std::sqrt(4.5))
                                   : (use_pat8 ? (0.05 / std::sqrt(3.2)) : (0.05 / std::sqrt(2.0))))
                        : 0.05;
                    auto rand_n05 = [&]() noexcept -> float {
                        const double u1 = std::max(1e-12, (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0));
                        const double u2 = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
                        return static_cast<float>(init_std * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.2831853071795864769 * u2));
                    };
                    for (uint32_t r = 0u; r < row_wpos; ++r) {
                        for (int f = 0; f < kRank; ++f) ds_rows[r].w[f] = rand_n05();
                    }
                }

                // Stage-wise linear Exact Mobility state: [0..31] my_mob, [32..63] opp_mob, [64..128] mob_diff
                struct DsLinMobStage {
                    float    w[129]{};
                    float    m[129]{};
                    float    v[129]{};
                    uint32_t step[129]{};
                };
                std::vector<DsLinMobStage> ds_lin_mob;
                if (use_lin_mob) ds_lin_mob.resize(static_cast<size_t>(n_stages));

                struct DsL2Stage {
                    float    w1[16][64]{};
                    float    m_w1[16][64]{};
                    float    v_w1[16][64]{};
                    float    b1[16]{};
                    float    m_b1[16]{};
                    float    v_b1[16]{};
                    float    w2[16]{};
                    float    m_w2[16]{};
                    float    v_w2[16]{};
                    uint32_t step = 0u;
                };
                struct DsL2GradAcc {
                    struct St {
                        double   d_w1[16][64]{};
                        double   d_b1[16]{};
                        double   d_w2[16]{};
                        uint32_t cnt = 0u;
                    };
                    std::vector<St> st;
                    void init(int ns) { st.assign(static_cast<size_t>(ns), St{}); }
                    void clear() {
                        for (auto& x : st) {
                            if (x.cnt == 0u) continue;
                            std::memset(x.d_w1, 0, sizeof(x.d_w1));
                            std::memset(x.d_b1, 0, sizeof(x.d_b1));
                            std::memset(x.d_w2, 0, sizeof(x.d_w2));
                            x.cnt = 0u;
                        }
                    }
                };
                std::vector<DsL2Stage> ds_l2;
                std::vector<DsL2GradAcc> t_l2_acc;
                if (use_l2) {
                    ds_l2.resize(static_cast<size_t>(n_stages));
                    t_l2_acc.resize(static_cast<size_t>(n_threads));
                    for (auto& la : t_l2_acc) la.init(n_stages);
                    uint64_t rng_l2 = cfg.seed ^ 0xE420123456789ABCULL;
                    auto next_u64 = [&]() noexcept -> uint64_t {
                        uint64_t z = (rng_l2 += 0x9E3779B97F4A7C15ULL);
                        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                        return z ^ (z >> 31);
                    };
                    auto rand_n = [&](double std_v) noexcept -> float {
                        const double u1 = std::max(1e-12, (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0));
                        const double u2 = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
                        return static_cast<float>(std_v * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.2831853071795864769 * u2));
                    };
                    for (int st = 0; st < n_stages; ++st) {
                        auto& l2s = ds_l2[static_cast<size_t>(st)];
                        for (int j = 0; j < 16; ++j) {
                            for (int i = 0; i < 64; ++i) l2s.w1[j][i] = rand_n(0.15);
                            l2s.b1[j] = 0.10f;
                            l2s.w2[j] = rand_n(0.02);
                        }
                    }
                }

                const bool use_hl = (cfg.fm_hl_weight > 0.0f);
                constexpr int kHlBins = 33;
                float hl_w[kHlBins][kHDim]{};
                float hl_m[kHlBins][kHDim]{};
                float hl_v[kHlBins][kHDim]{};
                float hl_b[kHlBins]{};
                float hl_bm[kHlBins]{};
                float hl_bv[kHlBins]{};
                uint32_t hl_step = 0u;
                if (use_hl) {
                    uint64_t rng_st = cfg.seed ^ 0x484C335AULL;
                    auto next_u64 = [&]() noexcept -> uint64_t {
                        uint64_t z = (rng_st += 0x9E3779B97F4A7C15ULL);
                        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                        return z ^ (z >> 31);
                    };
                    for (int b = 0; b < kHlBins; ++b) {
                        for (int k = 0; k < kHDim; ++k) {
                            const double u1 = std::max(1e-12, (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0));
                            const double u2 = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
                            hl_w[b][k] = static_cast<float>(0.05 * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.2831853071795864769 * u2));
                        }
                    }
                }

                const bool use_own = (cfg.fm_own_weight > 0.0f && rep.own_sample_count > 0u);
                const detail::OwnLocalTable& own_ltbl = detail::own_local_table();
                float own_gw[detail::kOwnGlobalOrbits][kHDim]{};
                float own_gm[detail::kOwnGlobalOrbits][kHDim]{};
                float own_gv_m[detail::kOwnGlobalOrbits][kHDim]{};
                float own_gb[detail::kOwnGlobalOrbits]{};
                float own_gbm[detail::kOwnGlobalOrbits]{};
                float own_gbv[detail::kOwnGlobalOrbits]{};
                float own_lw[5][5][kHDim]{};
                float own_lm[5][5][kHDim]{};
                float own_lv[5][5][kHDim]{};
                float own_lb[5][5]{};
                float own_lbm[5][5]{};
                float own_lbv[5][5]{};
                uint32_t own_step = 0u;
                std::vector<detail::OwnAuxGradAcc<kRank>> t_own_acc;
                if (use_own) {
                    t_own_acc.resize(static_cast<size_t>(n_threads));
                    uint64_t rng_st = cfg.seed ^ 0x4F574E3634ULL;
                    auto next_u64 = [&]() noexcept -> uint64_t {
                        uint64_t z = (rng_st += 0x9E3779B97F4A7C15ULL);
                        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                        return z ^ (z >> 31);
                    };
                    auto rand_n05 = [&]() noexcept -> float {
                        const double u1 = std::max(1e-12, (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0));
                        const double u2 = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
                        return static_cast<float>(0.05 * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.2831853071795864769 * u2));
                    };
                    for (int o = 0; o < detail::kOwnGlobalOrbits; ++o) {
                        for (int m = 0; m < kHDim; ++m) own_gw[o][m] = rand_n05();
                    }
                    for (int ft = 0; ft < 5; ++ft) {
                        for (int o = 0; o < detail::kOwnLocalNumOrbs[ft]; ++o) {
                            for (int m = 0; m < kHDim; ++m) own_lw[ft][o][m] = rand_n05();
                        }
                    }
                }

                auto extract_ds_rows = [&](const uint16_t eff[kNumPatterns],
                                           uint8_t dp, uint8_t par_i, uint8_t pot_i, uint8_t est_i,
                                           uint8_t my_mob, uint8_t opp_mob,
                                           uint32_t out_rows[44]) noexcept {
                    int k = 0;
                    if constexpr (EvalT::kPatternVer == 3 && kRank == 32) {
                        if (use_p10) {
                            const auto& pluts = EvalT::p10_canon_luts();
                            for (int p = 0;  p < 4;  ++p) out_rows[k++] = EvalT::kP10TypeOff[0] + pluts.lr[EvalT::fast_mod_6561(eff[p])];
                            for (int p = 8;  p < 12; ++p) out_rows[k++] = EvalT::kP10TypeOff[1] + pluts.t2[EvalT::fast_mod_6561(eff[p])];
                            for (int p = 12; p < 16; ++p) out_rows[k++] = EvalT::kP10TypeOff[2] + pluts.t3[EvalT::fast_mod_6561(eff[p])];
                            for (int p = 32; p < 36; ++p) out_rows[k++] = EvalT::kP10TypeOff[3] + pluts.lr[EvalT::fast_mod_6561(eff[p])];
                            for (int p = 36; p < 40; ++p) out_rows[k++] = EvalT::kP10TypeOff[4] + pluts.lr[EvalT::fast_mod_6561(eff[p])];
                            for (int p = 40; p < 44; ++p) out_rows[k++] = EvalT::kP10TypeOff[5] + pluts.lr[EvalT::fast_mod_6561(eff[p])];
                            for (int p = 44; p < 46; ++p) out_rows[k++] = EvalT::kP10TypeOff[6] + pluts.lr[EvalT::fast_mod_6561(eff[p])];
                            for (int p = 46; p < 48; ++p) out_rows[k++] = EvalT::kP10TypeOff[7] + pluts.t11[eff[p]];
                            for (int p = 48; p < 52; ++p) out_rows[k++] = EvalT::kP10TypeOff[8] + pluts.t12[EvalT::fast_mod_2187(eff[p])];
                            for (int p = 52; p < 56; ++p) out_rows[k++] = EvalT::kP10TypeOff[9] + pluts.t13[eff[p]];
                        } else {
                            constexpr auto kP = EvalT::kFmPatIdx;
                            for (int i = 0;  i < 4;  ++i) out_rows[k++] = c8_off[0] + canon8_compact[0][EvalT::fast_mod_6561(eff[kP[static_cast<size_t>(i)]])];
                            for (int i = 4;  i < 8;  ++i) out_rows[k++] = c8_off[1] + canon8_compact[1][EvalT::fast_mod_6561(eff[kP[static_cast<size_t>(i)]])];
                            for (int i = 8;  i < 12; ++i) out_rows[k++] = c8_off[2] + canon8_compact[2][EvalT::fast_mod_6561(eff[kP[static_cast<size_t>(i)]])];
                            for (int i = 12; i < 14; ++i) out_rows[k++] = c8_off[3] + canon8_compact[3][EvalT::fast_mod_6561(eff[kP[static_cast<size_t>(i)]])];
                            for (int i = 14; i < 16; ++i) out_rows[k++] = c8_off[4] + canon8_compact[4][eff[kP[static_cast<size_t>(i)]]];
                            if (use_pat8) {
                                for (int p = 36; p < 40; ++p) out_rows[k++] = ext_off[0] + ext_compact[0][EvalT::fm_idx_lr5(eff[p])];
                                for (int p = 40; p < 44; ++p) out_rows[k++] = ext_off[1] + ext_compact[1][EvalT::fm_idx_lr5(eff[p])];
                                for (int p = 52; p < 56; ++p) out_rows[k++] = ext_off[2] + ext_compact[2][eff[p]];
                            }
                        }
                    } else {
                        constexpr auto kP = EvalT::kFmPatIdx;
                        for (int i = 0;  i < 4;  ++i) out_rows[k++] = c8_off[0] + canon8_compact[0][EvalT::fast_mod_6561(eff[kP[static_cast<size_t>(i)]])];
                        for (int i = 4;  i < 8;  ++i) out_rows[k++] = c8_off[1] + canon8_compact[1][EvalT::fast_mod_6561(eff[kP[static_cast<size_t>(i)]])];
                        for (int i = 8;  i < 12; ++i) out_rows[k++] = c8_off[2] + canon8_compact[2][EvalT::fast_mod_6561(eff[kP[static_cast<size_t>(i)]])];
                        for (int i = 12; i < 14; ++i) out_rows[k++] = c8_off[3] + canon8_compact[3][EvalT::fast_mod_6561(eff[kP[static_cast<size_t>(i)]])];
                        for (int i = 14; i < 16; ++i) out_rows[k++] = c8_off[4] + canon8_compact[4][eff[kP[static_cast<size_t>(i)]]];
                    }
                    out_rows[k++] = row_surplus + static_cast<uint32_t>(dp);
                    out_rows[k++] = row_parity  + static_cast<uint32_t>(par_i);
                    out_rows[k++] = row_potmob  + static_cast<uint32_t>(pot_i);
                    out_rows[k++] = row_estab   + static_cast<uint32_t>(est_i);
                    if (use_mob) {
                        out_rows[k++] = row_mymob  + static_cast<uint32_t>(my_mob);
                        out_rows[k++] = row_oppmob + static_cast<uint32_t>(opp_mob);
                    }
                };

                struct DsRowGrad    { uint32_t row; float g[kRank]; };
                struct DsHlGrad     { float h[kHDim]; float dl[kHlBins]; };
                struct DsMobGradRec { uint8_t st; uint8_t idx; float g; };
                std::vector<std::vector<DsRowGrad>>    t_ds_grads(static_cast<size_t>(n_threads));
                std::vector<std::vector<DsHlGrad>>     t_hl_grads(static_cast<size_t>(n_threads));
                std::vector<std::vector<DsMobGradRec>> t_mob_grads;
                if (use_lin_mob) t_mob_grads.resize(static_cast<size_t>(n_threads));

                std::vector<uint32_t> ds_stamps(total_rows, 0u);
                std::vector<double>   ds_acc(static_cast<size_t>(total_rows) * kRank, 0.0);
                std::vector<uint32_t> ds_touched;
                ds_touched.reserve(8192u);
                uint32_t ds_gen = 0u;

                std::vector<uint32_t> mob_stamps(use_lin_mob ? static_cast<size_t>(n_stages) * 129u : 0u, 0u);
                std::vector<double>   mob_acc(use_lin_mob ? static_cast<size_t>(n_stages) * 129u : 0u, 0.0);
                std::vector<uint32_t> mob_touched;
                if (use_lin_mob) mob_touched.reserve(1024u);
                uint32_t mob_gen = 0u;

                const size_t step_sz = static_cast<size_t>(std::max(256, cfg.batch_size));
                auto build_epoch_order = [&](std::vector<uint64_t>& out_order) {
                    ctx.build_epoch_order(out_order, rng_);
                };
                auto filter_and_weight_sample = [&](uint64_t idx, const Sample32& s, double& target_d, double& wt,
                                                    double* out_hard_target = nullptr) noexcept -> bool {
                    return ctx.filter_and_weight_sample(idx, s, target_d, wt, out_hard_target);
                };
                const size_t ds_batches_per_ep = std::max<size_t>(1u, (train_idx.size() + step_sz - 1u) / step_sz);
                const size_t ds_total_batches  = static_cast<size_t>(cfg.fm_epochs) * ds_batches_per_ep;
                size_t ds_global_batch = 0u;
                std::vector<uint64_t> ds_order;

                auto apply_ds_updates = [&](float lr_cur, size_t bn_cur,
                                            const std::vector<std::vector<DsRowGrad>>* extra_ds_grads = nullptr,
                                            const std::vector<std::vector<DsMobGradRec>>* extra_mob_grads = nullptr) {
                    if (++ds_gen == 0u) {
                        std::fill(ds_stamps.begin(), ds_stamps.end(), 0u);
                        ds_gen = 1u;
                    }
                    ds_touched.clear();
                    auto ingest_ds_vec = [&](const std::vector<DsRowGrad>& vec) {
                        for (const auto& rec : vec) {
                            const uint32_t r = rec.row;
                            double* dst = ds_acc.data() + static_cast<size_t>(r) * kRank;
                            if (ds_stamps[r] != ds_gen) {
                                ds_stamps[r] = ds_gen;
                                for (int f = 0; f < kRank; ++f) dst[f] = static_cast<double>(rec.g[f]);
                                ds_touched.push_back(r);
                            } else {
                                for (int f = 0; f < kRank; ++f) dst[f] += static_cast<double>(rec.g[f]);
                            }
                        }
                    };
                    for (int t = 0; t < n_threads; ++t) {
                        ingest_ds_vec(t_ds_grads[static_cast<size_t>(t)]);
                    }
                    if (extra_ds_grads != nullptr) {
                        for (int t = 0; t < n_threads; ++t) {
                            ingest_ds_vec((*extra_ds_grads)[static_cast<size_t>(t)]);
                        }
                    }
                    static const auto ds_bc1_lut = []() {
                        std::array<float, 256> lut{};
                        lut[0] = 1.0f;
                        double p = 1.0;
                        for (size_t s = 1; s < 256; ++s) {
                            p *= 0.9;
                            lut[s] = static_cast<float>(1.0 / (1.0 - p));
                        }
                        return lut;
                    }();
                    static const auto ds_bc2_lut = []() {
                        std::array<float, 4096> lut{};
                        lut[0] = 1.0f;
                        double p = 1.0;
                        for (size_t s = 1; s < 4096; ++s) {
                            p *= 0.999;
                            lut[s] = static_cast<float>(1.0 / (1.0 - p));
                        }
                        return lut;
                    }();
                    const float inv_bn = 1.0f / static_cast<float>(std::max<size_t>(1u, bn_cur));
                    for (uint32_t r : ds_touched) {
                        auto& rw = ds_rows[r];
                        ++rw.step;
                        const float bc1_f = (rw.step < 256u) ? ds_bc1_lut[rw.step] : 1.0f;
                        const float bc2_f = (rw.step < 4096u)
                            ? ds_bc2_lut[rw.step]
                            : static_cast<float>(1.0 / (1.0 - std::pow(0.999, static_cast<double>(rw.step))));
                        const bool is_bias = (r >= row_bias && r < row_wpair);
                        const bool is_wout = (r >= row_wpos && r < row_bias) || (r >= row_wpair);
                        const float wd     = is_bias ? 0.0f : cfg.fm_l2_reg;
                        const float lim    = is_bias ? 16.0f : (is_wout ? 4.0f : 1.984f);
                        const double* gsrc = ds_acc.data() + static_cast<size_t>(r) * kRank;
                        const int f_lim    = (r >= row_wpair) ? (kRank / 2) : kRank;
                        for (int f = 0; f < f_lim; ++f) {
                            const float g = static_cast<float>(gsrc[f]) * inv_bn;
                            rw.m[f] = 0.9f * rw.m[f] + 0.1f * g;
                            rw.v[f] = 0.999f * rw.v[f] + 0.001f * g * g;
                            const float mhat = rw.m[f] * bc1_f;
                            const float vhat = rw.v[f] * bc2_f;
                            const float upd  = lr_cur * mhat / (std::sqrt(vhat) + 1.0e-6f) + lr_cur * wd * rw.w[f];
                            rw.w[f] = std::clamp(rw.w[f] - upd, -lim, lim);
                        }
                    }

                    if (use_lin_mob) {
                        if (++mob_gen == 0u) {
                            std::fill(mob_stamps.begin(), mob_stamps.end(), 0u);
                            mob_gen = 1u;
                        }
                        mob_touched.clear();
                        auto ingest_mob_vec = [&](const std::vector<DsMobGradRec>& vec) {
                            for (const auto& rec : vec) {
                                const uint32_t flat = static_cast<uint32_t>(rec.st) * 129u + static_cast<uint32_t>(rec.idx);
                                if (mob_stamps[flat] != mob_gen) {
                                    mob_stamps[flat] = mob_gen;
                                    mob_acc[flat] = static_cast<double>(rec.g);
                                    mob_touched.push_back(flat);
                                } else {
                                    mob_acc[flat] += static_cast<double>(rec.g);
                                }
                            }
                        };
                        for (int t = 0; t < n_threads; ++t) {
                            ingest_mob_vec(t_mob_grads[static_cast<size_t>(t)]);
                        }
                        if (extra_mob_grads != nullptr) {
                            for (int t = 0; t < n_threads; ++t) {
                                ingest_mob_vec((*extra_mob_grads)[static_cast<size_t>(t)]);
                            }
                        }
                        for (uint32_t flat : mob_touched) {
                            const uint32_t st_u = flat / 129u;
                            const uint32_t k_u  = flat % 129u;
                            auto& ms = ds_lin_mob[static_cast<size_t>(st_u)];
                            const float g = static_cast<float>(mob_acc[flat]) * inv_bn;
                            adamw_update(ms.w[k_u], ms.m[k_u], ms.v[k_u], ms.step[k_u], g, lr_cur, 0.0f, mob_lim);
                        }
                    }

                    if (use_l2) {
                        for (int st = 0; st < n_stages; ++st) {
                            uint32_t total_cnt = 0u;
                            for (int t = 0; t < n_threads; ++t) {
                                total_cnt += t_l2_acc[static_cast<size_t>(t)].st[static_cast<size_t>(st)].cnt;
                            }
                            if (total_cnt == 0u) continue;
                            double g_w1[16][64]{};
                            double g_b1[16]{};
                            double g_w2[16]{};
                            for (int t = 0; t < n_threads; ++t) {
                                const auto& src = t_l2_acc[static_cast<size_t>(t)].st[static_cast<size_t>(st)];
                                if (src.cnt == 0u) continue;
                                for (int j = 0; j < 16; ++j) {
                                    g_b1[j] += src.d_b1[j];
                                    g_w2[j] += src.d_w2[j];
                                    for (int i = 0; i < 64; ++i) g_w1[j][i] += src.d_w1[j][i];
                                }
                            }
                            auto& l2s = ds_l2[static_cast<size_t>(st)];
                            ++l2s.step;
                            const float bc1_f = (l2s.step < 256u)
                                ? ds_bc1_lut[l2s.step]
                                : static_cast<float>(1.0 / (1.0 - std::pow(0.9, static_cast<double>(l2s.step))));
                            const float bc2_f = (l2s.step < 4096u)
                                ? ds_bc2_lut[l2s.step]
                                : static_cast<float>(1.0 / (1.0 - std::pow(0.999, static_cast<double>(l2s.step))));
                            for (int j = 0; j < 16; ++j) {
                                {
                                    const float gb = static_cast<float>(g_b1[j]) * inv_bn;
                                    l2s.m_b1[j] = 0.9f * l2s.m_b1[j] + 0.1f * gb;
                                    l2s.v_b1[j] = 0.999f * l2s.v_b1[j] + 0.001f * gb * gb;
                                    const float upd = lr_cur * (l2s.m_b1[j] * bc1_f) / (std::sqrt(l2s.v_b1[j] * bc2_f) + 1.0e-6f);
                                    l2s.b1[j] = std::clamp(l2s.b1[j] - upd, -16.0f, 16.0f);
                                }
                                {
                                    const float gw2 = static_cast<float>(g_w2[j]) * inv_bn;
                                    l2s.m_w2[j] = 0.9f * l2s.m_w2[j] + 0.1f * gw2;
                                    l2s.v_w2[j] = 0.999f * l2s.v_w2[j] + 0.001f * gw2 * gw2;
                                    const float upd = lr_cur * (l2s.m_w2[j] * bc1_f) / (std::sqrt(l2s.v_w2[j] * bc2_f) + 1.0e-6f)
                                                    + lr_cur * cfg.fm_l2_reg * l2s.w2[j];
                                    l2s.w2[j] = std::clamp(l2s.w2[j] - upd, -4.0f, 4.0f);
                                }
                                for (int i = 0; i < 64; ++i) {
                                    const float gw1 = static_cast<float>(g_w1[j][i]) * inv_bn;
                                    l2s.m_w1[j][i] = 0.9f * l2s.m_w1[j][i] + 0.1f * gw1;
                                    l2s.v_w1[j][i] = 0.999f * l2s.v_w1[j][i] + 0.001f * gw1 * gw1;
                                    const float upd = lr_cur * (l2s.m_w1[j][i] * bc1_f) / (std::sqrt(l2s.v_w1[j][i] * bc2_f) + 1.0e-6f)
                                                    + lr_cur * cfg.fm_l2_reg * l2s.w1[j][i];
                                    l2s.w1[j][i] = std::clamp(l2s.w1[j][i] - upd, -1.98f, 1.98f);
                                }
                            }
                        }
                    }

                    if (use_hl) {
                        double gw[kHlBins][kHDim]{};
                        double gb[kHlBins]{};
                        bool any_hl = false;
                        for (int t = 0; t < n_threads; ++t) {
                            for (const auto& hg : t_hl_grads[static_cast<size_t>(t)]) {
                                any_hl = true;
                                for (int b = 0; b < kHlBins; ++b) {
                                    const double dl = static_cast<double>(hg.dl[b]);
                                    gb[b] += dl;
                                    for (int k = 0; k < kHDim; ++k) {
                                        gw[b][k] += dl * static_cast<double>(hg.h[k]);
                                    }
                                }
                            }
                        }
                        if (any_hl) {
                            ++hl_step;
                            const float bc1_f = static_cast<float>(1.0 / (1.0 - std::pow(0.9, static_cast<double>(hl_step))));
                            const float bc2_f = static_cast<float>(1.0 / (1.0 - std::pow(0.999, static_cast<double>(hl_step))));
                            for (int b = 0; b < kHlBins; ++b) {
                                const float gbb = static_cast<float>(gb[b]) * inv_bn;
                                hl_bm[b] = 0.9f * hl_bm[b] + 0.1f * gbb;
                                hl_bv[b] = 0.999f * hl_bv[b] + 0.001f * gbb * gbb;
                                const float mhat_b = hl_bm[b] * bc1_f;
                                const float vhat_b = hl_bv[b] * bc2_f;
                                hl_b[b]  = std::clamp(
                                    hl_b[b] - lr_cur * mhat_b / (std::sqrt(vhat_b) + 1.0e-6f), -16.0f, 16.0f);
                                for (int k = 0; k < kHDim; ++k) {
                                    const float gww = static_cast<float>(gw[b][k]) * inv_bn;
                                    hl_m[b][k] = 0.9f * hl_m[b][k] + 0.1f * gww;
                                    hl_v[b][k] = 0.999f * hl_v[b][k] + 0.001f * gww * gww;
                                    const float mhat_w = hl_m[b][k] * bc1_f;
                                    const float vhat_w = hl_v[b][k] * bc2_f;
                                    const float upd = lr_cur * mhat_w / (std::sqrt(vhat_w) + 1.0e-6f)
                                                    + lr_cur * cfg.fm_l2_reg * hl_w[b][k];
                                    hl_w[b][k] = std::clamp(hl_w[b][k] - upd, -4.0f, 4.0f);
                                }
                            }
                        }
                    }

                    if (use_own) {
                        detail::OwnAuxGradAcc<kRank> own_sum{};
                        for (int t = 0; t < n_threads; ++t) {
                            const auto& oa = t_own_acc[static_cast<size_t>(t)];
                            if (!oa.any) continue;
                            own_sum.any = true;
                            for (int o = 0; o < detail::kOwnGlobalOrbits; ++o) {
                                own_sum.d_gb[o] += oa.d_gb[o];
                                for (int m = 0; m < kHDim; ++m) own_sum.d_gw[o][m] += oa.d_gw[o][m];
                            }
                            for (int ft = 0; ft < 5; ++ft) {
                                for (int o = 0; o < detail::kOwnLocalNumOrbs[ft]; ++o) {
                                    own_sum.d_lb[ft][o] += oa.d_lb[ft][o];
                                    for (int m = 0; m < kHDim; ++m) own_sum.d_lw[ft][o][m] += oa.d_lw[ft][o][m];
                                }
                            }
                        }
                        if (own_sum.any) {
                            ++own_step;
                            const float bc1_f = static_cast<float>(1.0 / (1.0 - std::pow(0.9, static_cast<double>(own_step))));
                            const float bc2_f = static_cast<float>(1.0 / (1.0 - std::pow(0.999, static_cast<double>(own_step))));
                            for (int o = 0; o < detail::kOwnGlobalOrbits; ++o) {
                                const float gbb = static_cast<float>(own_sum.d_gb[o]) * inv_bn;
                                own_gbm[o] = 0.9f * own_gbm[o] + 0.1f * gbb;
                                own_gbv[o] = 0.999f * own_gbv[o] + 0.001f * gbb * gbb;
                                own_gb[o]  = std::clamp(
                                    own_gb[o] - lr_cur * (own_gbm[o] * bc1_f) / (std::sqrt(own_gbv[o] * bc2_f) + 1.0e-6f),
                                    -16.0f, 16.0f);
                                for (int m = 0; m < kHDim; ++m) {
                                    const float gww = static_cast<float>(own_sum.d_gw[o][m]) * inv_bn;
                                    own_gm[o][m]   = 0.9f * own_gm[o][m] + 0.1f * gww;
                                    own_gv_m[o][m] = 0.999f * own_gv_m[o][m] + 0.001f * gww * gww;
                                    const float upd = lr_cur * (own_gm[o][m] * bc1_f) / (std::sqrt(own_gv_m[o][m] * bc2_f) + 1.0e-6f)
                                                    + lr_cur * cfg.fm_l2_reg * own_gw[o][m];
                                    own_gw[o][m] = std::clamp(own_gw[o][m] - upd, -4.0f, 4.0f);
                                }
                            }
                            for (int ft = 0; ft < 5; ++ft) {
                                for (int o = 0; o < detail::kOwnLocalNumOrbs[ft]; ++o) {
                                    const float gbb = static_cast<float>(own_sum.d_lb[ft][o]) * inv_bn;
                                    own_lbm[ft][o] = 0.9f * own_lbm[ft][o] + 0.1f * gbb;
                                    own_lbv[ft][o] = 0.999f * own_lbv[ft][o] + 0.001f * gbb * gbb;
                                    own_lb[ft][o]  = std::clamp(
                                        own_lb[ft][o] - lr_cur * (own_lbm[ft][o] * bc1_f) / (std::sqrt(own_lbv[ft][o] * bc2_f) + 1.0e-6f),
                                        -16.0f, 16.0f);
                                    for (int m = 0; m < kHDim; ++m) {
                                        const float gww = static_cast<float>(own_sum.d_lw[ft][o][m]) * inv_bn;
                                        own_lm[ft][o][m] = 0.9f * own_lm[ft][o][m] + 0.1f * gww;
                                        own_lv[ft][o][m] = 0.999f * own_lv[ft][o][m] + 0.001f * gww * gww;
                                        const float upd = lr_cur * (own_lm[ft][o][m] * bc1_f) / (std::sqrt(own_lv[ft][o][m] * bc2_f) + 1.0e-6f)
                                                        + lr_cur * cfg.fm_l2_reg * own_lw[ft][o][m];
                                        own_lw[ft][o][m] = std::clamp(own_lw[ft][o][m] - upd, -4.0f, 4.0f);
                                    }
                                }
                            }
                        }
                    }
                };

                auto forward_ds_only = [&](int st_id, const uint32_t frows[44],
                                           uint8_t my_mob, uint8_t opp_mob,
                                           float S[kRank], float s_clamped[kRank]) noexcept -> float {
                    const uint32_t r_wp = row_wpos + static_cast<uint32_t>(st_id);
                    const uint32_t r_wn = row_wneg + static_cast<uint32_t>(st_id);
                    const uint32_t r_b  = row_bias + static_cast<uint32_t>(st_id);
                    for (int f = 0; f < kRank; ++f) S[f] = ds_rows[r_b].w[f];
                    for (int j = 0; j < n_frows; ++j) {
                        const float* vj = ds_rows[frows[j]].w;
                        for (int f = 0; f < kRank; ++f) S[f] += vj[f];
                    }
                    float acc = 0.0f;
                    for (int f = 0; f < kRank; ++f) {
                        const float sc = std::clamp(S[f], -16.0f, 16.0f);
                        s_clamped[f] = sc;
                        const float p = (sc > 0.0f) ? sc : 0.0f;
                        const float n = (sc < 0.0f) ? (-sc) : 0.0f;
                        acc += ds_rows[r_wp].w[f] * (p * p) + ds_rows[r_wn].w[f] * (n * n);
                    }
                    float out = 0.5f * acc;
                    if (use_pw) {
                        const float* wp_row = ds_rows[row_wpair + static_cast<uint32_t>(st_id)].w;
                        float pw_acc = 0.0f;
                        for (int off = 0; off < kRank; off += 16) {
                            for (int k = 0; k < 8; ++k) {
                                pw_acc += wp_row[(off >> 1) + k] * (s_clamped[off + k] * s_clamped[off + 8 + k]);
                            }
                        }
                        out += 0.5f * pw_acc;
                    }
                    if constexpr (kRank == 32) {
                        if (use_l2) {
                            const auto& l2s = ds_l2[static_cast<size_t>(st_id)];
                            float u[64];
                            for (int f = 0; f < 32; ++f) {
                                const float sc = s_clamped[f];
                                const float p  = (sc > 0.0f) ? sc : 0.0f;
                                const float n  = (sc < 0.0f) ? (-sc) : 0.0f;
                                u[f]      = (p * p) * (1.0f / 256.0f);
                                u[32 + f] = (n * n) * (1.0f / 256.0f);
                            }
                            float out_l2 = 0.0f;
                            for (int j = 0; j < 16; ++j) {
                                float z2 = l2s.b1[j];
                                for (int i = 0; i < 64; ++i) z2 += l2s.w1[j][i] * u[i];
                                const float c2 = std::clamp(z2, 0.0f, 4.0f);
                                out_l2 += l2s.w2[j] * (c2 * c2);
                            }
                            out += out_l2;
                        }
                    }
                    if (use_lin_mob) {
                        const auto& ms = ds_lin_mob[static_cast<size_t>(st_id)];
                        const int mdiff = 32 + static_cast<int>(my_mob) - static_cast<int>(opp_mob);
                        out += ms.w[my_mob] + ms.w[32 + opp_mob] + ms.w[64 + mdiff];
                    }
                    return out;
                };

                auto push_ds_backward = [&](std::vector<DsRowGrad>& dg_out, int st_id, const uint32_t frows[44],
                                            const float S[kRank], float g_val, const float* aux_S_ptr,
                                            float s_clamped[kRank],
                                            const float (*own_gv)[kRank] = nullptr,
                                            DsL2GradAcc* l2_acc = nullptr) {
                    const uint32_t r_wp = row_wpos + static_cast<uint32_t>(st_id);
                    const uint32_t r_wn = row_wneg + static_cast<uint32_t>(st_id);
                    const uint32_t r_b  = row_bias + static_cast<uint32_t>(st_id);
                    float ds_tmp = 0.0f;
                    float g_wp[kRank], g_wn[kRank], g_S[kRank];
                    detail::eval_dual_screlu_loss_and_grads<kRank>(
                        S, ds_rows[r_wp].w, ds_rows[r_wn].w, g_val, aux_S_ptr,
                        ds_tmp, s_clamped, g_wp, g_wn, g_S);
                    if (use_pw) {
                        const uint32_t r_wpr = row_wpair + static_cast<uint32_t>(st_id);
                        const float* wp_row = ds_rows[r_wpr].w;
                        DsRowGrad gwpr{};
                        gwpr.row = r_wpr;
                        for (int f = 0; f < kRank; ++f) gwpr.g[f] = 0.0f;
                        const float half_gv = 0.5f * g_val;
                        for (int off = 0; off < kRank; off += 16) {
                            for (int k = 0; k < 8; ++k) {
                                const int ia = off + k;
                                const int ib = off + 8 + k;
                                const int j  = (off >> 1) + k;
                                const float sa = s_clamped[ia];
                                const float sb = s_clamped[ib];
                                gwpr.g[j] = half_gv * (sa * sb);
                                const float wj = wp_row[j];
                                if (S[ia] > -16.0f && S[ia] < 16.0f) g_S[ia] += half_gv * wj * sb;
                                if (S[ib] > -16.0f && S[ib] < 16.0f) g_S[ib] += half_gv * wj * sa;
                            }
                        }
                        dg_out.push_back(gwpr);
                    }
                    if constexpr (kRank == 32) {
                        if (use_l2 && l2_acc != nullptr) {
                            const auto& l2s = ds_l2[static_cast<size_t>(st_id)];
                            float out_l2_tmp = 0.0f;
                            float gw1[16][64], gb1[16], gw2[16], gS_l2[32];
                            detail::eval_dual_screlu_l2_loss_and_grads(
                                S, l2s.w1, l2s.b1, l2s.w2, g_val,
                                out_l2_tmp, gw1, gb1, gw2, gS_l2);
                            auto& dst = l2_acc->st[static_cast<size_t>(st_id)];
                            dst.cnt += 1u;
                            for (int j = 0; j < 16; ++j) {
                                dst.d_b1[j] += static_cast<double>(gb1[j]);
                                dst.d_w2[j] += static_cast<double>(gw2[j]);
                                for (int i = 0; i < 64; ++i) dst.d_w1[j][i] += static_cast<double>(gw1[j][i]);
                            }
                            for (int f = 0; f < 32; ++f) g_S[f] += gS_l2[f];
                        }
                    } else {
                        (void)l2_acc;
                    }
                    DsRowGrad gwp{}; gwp.row = r_wp;
                    DsRowGrad gwn{}; gwn.row = r_wn;
                    DsRowGrad gb{};  gb.row  = r_b;
                    for (int f = 0; f < kRank; ++f) {
                        gwp.g[f] = g_wp[f];
                        gwn.g[f] = g_wn[f];
                        gb.g[f]  = g_S[f];
                    }
                    dg_out.push_back(gwp);
                    dg_out.push_back(gwn);
                    dg_out.push_back(gb);
                    const size_t base_dg = dg_out.size();
                    for (int j = 0; j < n_frows; ++j) {
                        DsRowGrad gv{};
                        gv.row = frows[j];
                        for (int f = 0; f < kRank; ++f) gv.g[f] = g_S[f];
                        dg_out.push_back(gv);
                    }
                    if (own_gv != nullptr) {
                        for (int m = 0; m < 16; ++m) {
                            const int j = use_p10 ? EvalT::kP10OwnFrowIdx[static_cast<size_t>(m)] : m;
                            for (int f = 0; f < kRank; ++f) {
                                dg_out[base_dg + static_cast<size_t>(j)].g[f] += own_gv[m][f];
                            }
                        }
                    }
                };

                const float q_zero[kRank]{};
                for (int ep = 0; ep < cfg.fm_epochs; ++ep) {
                    build_epoch_order(ds_order);
                    for (size_t b0 = 0; b0 < ds_order.size(); b0 += step_sz) {
                        const size_t b1 = std::min(ds_order.size(), b0 + step_sz);
                        const size_t bn = b1 - b0;
                        const double prog = (ds_total_batches > 1u)
                            ? (static_cast<double>(ds_global_batch) / static_cast<double>(ds_total_batches - 1u))
                            : 0.0;
                        const float cos_f = static_cast<float>(0.5 * (1.0 + std::cos(3.14159265358979323846 * prog)));
                        const float lr = cfg.fm_lr_end + (cfg.fm_lr_start - cfg.fm_lr_end) * cos_f;
                        ++ds_global_batch;

                        trainer_pool->run([&](int tid) {
                            auto& dg_out = t_ds_grads[static_cast<size_t>(tid)];
                            auto& hg_out = t_hl_grads[static_cast<size_t>(tid)];
                            dg_out.clear();
                            hg_out.clear();
                            if (use_lin_mob) t_mob_grads[static_cast<size_t>(tid)].clear();
                            if (use_own) t_own_acc[static_cast<size_t>(tid)].clear();
                            if (use_l2)  t_l2_acc[static_cast<size_t>(tid)].clear();
                            const size_t s0 = b0 + (bn * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                            const size_t s1 = b0 + (bn * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                            uint16_t eff[kNumPatterns];
                            float g_grp[kNumGroups];
                            uint32_t frows[44];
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

                                const float pred_lin = forward_hpf_linear(st_id, eff, g_grp, dp, par_i, pot_i, est_i);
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
                            }
                        });

                        apply_ds_updates(lr, bn);
                    }
                }

            run_phase2_ds_joint_impl<kRank>(
                ctx, use_mob, use_lin_mob, use_pw, use_p10, use_l2, use_hl, use_own,
                canon8_compact, c8_off,
                row_surplus, row_parity, row_potmob, row_estab,
                row_mymob, row_oppmob, row_wpos, row_wneg, row_bias, row_wpair,
                ds_rows, ds_lin_mob, ds_l2,
                hl_w, hl_b, own_ltbl, own_gw, own_gb, own_lw, own_lb, t_own_acc,
                t_ds_grads, t_hl_grads, t_mob_grads, t_l2_acc,
                ds_batches_per_ep, ds_order,
                extract_ds_rows, apply_ds_updates, forward_ds_only, push_ds_backward);
        } else {
            (void)ctx;
        }
    }
