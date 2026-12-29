                // Phase E32-A / E41: H=16 or H=32 Dual-SCReLU Zero-L2 NNUE residual head + toggleable Exact Mobility
                auto run_phase2_ds = [&](auto rank_tag) {
                constexpr int kRank    = decltype(rank_tag)::value;
                constexpr int kHDim    = 2 * kRank;
                constexpr int kFmTypes = EvalT::kFmNumTypes;
                const bool use_mob     = cfg.ds_exact_mob;
                const bool use_pat8    = (EvalT::kPatternVer == 3 && kRank == 32 && cfg.ds_pat8);
                const bool use_l2      = (kRank == 32 && cfg.ds_l2);
                const int  n_pat_rows  = use_pat8 ? 28 : 16;
                const int  n_frows     = n_pat_rows + 4 + (use_mob ? 2 : 0);

                const auto& canon8_raw = EvalT::fm_canon8_tables();
                std::array<std::vector<uint16_t>, kFmTypes> canon8_compact;
                std::array<uint32_t, kFmTypes> c8_off{};
                uint32_t total_pat_canon = 0u;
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
                const uint32_t total_rows  = row_bias    + static_cast<uint32_t>(n_stages);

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
                    const double init_std = (kRank == 32) ? (use_pat8 ? (0.05 / std::sqrt(3.2)) : (0.05 / std::sqrt(2.0))) : 0.05;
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
                if (use_mob) ds_lin_mob.resize(static_cast<size_t>(n_stages));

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
                                           uint32_t out_rows[34]) noexcept {
                    constexpr auto kP = EvalT::kFmPatIdx;
                    int k = 0;
                    for (int i = 0;  i < 4;  ++i) out_rows[k++] = c8_off[0] + canon8_compact[0][EvalT::fast_mod_6561(eff[kP[static_cast<size_t>(i)]])];
                    for (int i = 4;  i < 8;  ++i) out_rows[k++] = c8_off[1] + canon8_compact[1][EvalT::fast_mod_6561(eff[kP[static_cast<size_t>(i)]])];
                    for (int i = 8;  i < 12; ++i) out_rows[k++] = c8_off[2] + canon8_compact[2][EvalT::fast_mod_6561(eff[kP[static_cast<size_t>(i)]])];
                    for (int i = 12; i < 14; ++i) out_rows[k++] = c8_off[3] + canon8_compact[3][EvalT::fast_mod_6561(eff[kP[static_cast<size_t>(i)]])];
                    for (int i = 14; i < 16; ++i) out_rows[k++] = c8_off[4] + canon8_compact[4][eff[kP[static_cast<size_t>(i)]]];
                    if constexpr (EvalT::kPatternVer == 3 && kRank == 32) {
                        if (use_pat8) {
                            for (int p = 36; p < 40; ++p) out_rows[k++] = ext_off[0] + ext_compact[0][EvalT::fm_idx_lr5(eff[p])];
                            for (int p = 40; p < 44; ++p) out_rows[k++] = ext_off[1] + ext_compact[1][EvalT::fm_idx_lr5(eff[p])];
                            for (int p = 52; p < 56; ++p) out_rows[k++] = ext_off[2] + ext_compact[2][eff[p]];
                        }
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
                if (use_mob) t_mob_grads.resize(static_cast<size_t>(n_threads));

                std::vector<uint32_t> ds_stamps(total_rows, 0u);
                std::vector<double>   ds_acc(static_cast<size_t>(total_rows) * kRank, 0.0);
                std::vector<uint32_t> ds_touched;
                ds_touched.reserve(8192u);
                uint32_t ds_gen = 0u;

                std::vector<uint32_t> mob_stamps(use_mob ? static_cast<size_t>(n_stages) * 129u : 0u, 0u);
                std::vector<double>   mob_acc(use_mob ? static_cast<size_t>(n_stages) * 129u : 0u, 0.0);
                std::vector<uint32_t> mob_touched;
                if (use_mob) mob_touched.reserve(1024u);
                uint32_t mob_gen = 0u;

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
                    const float inv_bn = 1.0f / static_cast<float>(std::max<size_t>(1u, bn_cur));
                    for (uint32_t r : ds_touched) {
                        auto& rw = ds_rows[r];
                        ++rw.step;
                        const float bc1_f = static_cast<float>(1.0 / (1.0 - std::pow(0.9, static_cast<double>(rw.step))));
                        const float bc2_f = static_cast<float>(1.0 / (1.0 - std::pow(0.999, static_cast<double>(rw.step))));
                        const bool is_bias = (r >= row_bias);
                        const bool is_wout = (r >= row_wpos && r < row_bias);
                        const float wd     = is_bias ? 0.0f : cfg.fm_l2_reg;
                        const float lim    = is_bias ? 16.0f : (is_wout ? 4.0f : 1.984f);
                        const double* gsrc = ds_acc.data() + static_cast<size_t>(r) * kRank;
                        for (int f = 0; f < kRank; ++f) {
                            const float g = static_cast<float>(gsrc[f]) * inv_bn;
                            rw.m[f] = 0.9f * rw.m[f] + 0.1f * g;
                            rw.v[f] = 0.999f * rw.v[f] + 0.001f * g * g;
                            const float mhat = rw.m[f] * bc1_f;
                            const float vhat = rw.v[f] * bc2_f;
                            const float upd  = lr_cur * mhat / (std::sqrt(vhat) + 1.0e-6f) + lr_cur * wd * rw.w[f];
                            rw.w[f] = std::clamp(rw.w[f] - upd, -lim, lim);
                        }
                    }

                    if (use_mob) {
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
                            adamw_update(ms.w[k_u], ms.m[k_u], ms.v[k_u], ms.step[k_u], g, lr_cur, 0.0f, 31.5f);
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
                            const float bc1_f = static_cast<float>(1.0 / (1.0 - std::pow(0.9, static_cast<double>(l2s.step))));
                            const float bc2_f = static_cast<float>(1.0 / (1.0 - std::pow(0.999, static_cast<double>(l2s.step))));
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

                auto forward_ds_only = [&](int st_id, const uint32_t frows[34],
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
                    if (use_mob) {
                        const auto& ms = ds_lin_mob[static_cast<size_t>(st_id)];
                        const int mdiff = 32 + static_cast<int>(my_mob) - static_cast<int>(opp_mob);
                        out += ms.w[my_mob] + ms.w[32 + opp_mob] + ms.w[64 + mdiff];
                    }
                    return out;
                };

                auto push_ds_backward = [&](std::vector<DsRowGrad>& dg_out, int st_id, const uint32_t frows[34],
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
                    for (int j = 0; j < n_frows; ++j) {
                        DsRowGrad gv{};
                        gv.row = frows[j];
                        for (int f = 0; f < kRank; ++f) gv.g[f] = g_S[f];
                        if (own_gv != nullptr && j < 16) {
                            for (int f = 0; f < kRank; ++f) gv.g[f] += own_gv[j][f];
                        }
                        dg_out.push_back(gv);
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
                            if (use_mob) t_mob_grads[static_cast<size_t>(tid)].clear();
                            if (use_own) t_own_acc[static_cast<size_t>(tid)].clear();
                            if (use_l2)  t_l2_acc[static_cast<size_t>(tid)].clear();
                            const size_t s0 = b0 + (bn * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                            const size_t s1 = b0 + (bn * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                            uint16_t eff[kNumPatterns];
                            float g_grp[kNumGroups];
                            uint32_t frows[34];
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
                                        for (int k = 0; k < 16; ++k) v_inst[k] = ds_rows[frows[k]].w;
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
                                if (use_mob) {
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
                        if (use_mob) t_mob_pair_grads.resize(static_cast<size_t>(n_threads));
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
                                if (use_mob) t_mob_grads[static_cast<size_t>(tid)].clear();
                                if (use_own) t_own_acc[static_cast<size_t>(tid)].clear();
                                if (use_l2)  t_l2_acc[static_cast<size_t>(tid)].clear();
                                auto& jg_st = t_jlin_grads[static_cast<size_t>(tid)];
                                for (int st = 0; st < n_stages; ++st) jg_st[static_cast<size_t>(st)].clear();
                                if (do_jpair) {
                                    t_ds_pair_grads[static_cast<size_t>(tid)].clear();
                                    if (use_mob) t_mob_pair_grads[static_cast<size_t>(tid)].clear();
                                    auto& jpg_st = t_jlin_pair_grads[static_cast<size_t>(tid)];
                                    for (int st = 0; st < n_stages; ++st) jpg_st[static_cast<size_t>(st)].clear();
                                }

                                const size_t s0 = b0 + (bn * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                                const size_t s1 = b0 + (bn * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                                uint16_t eff[kNumPatterns];
                                uint32_t frows[34];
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
                                            for (int k = 0; k < 16; ++k) v_inst[k] = ds_rows[frows[k]].w;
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
                                    if (use_mob) {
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
                                    uint32_t fr1[34], fr2[34];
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

                                        if (use_mob) {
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
                                             (n_pr > 0u && use_mob) ? &t_mob_pair_grads : nullptr);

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
