// Responsibility: Phase E53-A P2Core-V5 (HybridV5Table) Phase 2 & 2.5 LP-FT Joint trainer.
// Hierarchical Global-1 + Bank-4 embeddings (15,309 rows/bank) + 22->32 spatial-linear W_sp
// + Pairwise-SCReLU (w_pos/w_neg/w_pair) + exact mobility linear + HL-Gauss aux + 1T==4T exact.

    void run_phase2_v5_train(TrainCtx& ctx) {
        if constexpr (EvalT::kPatternVer == 3 && !EvalT::kCanonD4) {
            constexpr int kRank    = EvalT::kV5Rank;       // 32
            constexpr int kPair    = EvalT::kV5PairDim;    // 16
            constexpr int kSpRaw   = EvalT::kV5SpRawDim;   // 22
            constexpr int kNBanks  = EvalT::kV5NumBanks;   // 4
            constexpr int kOffPat  = 0;
            constexpr int kOffSurp = EvalT::kV5BankTotalPatStates;              // 15,066
            constexpr int kOffPar  = kOffSurp + kSurplusStates;                  // 15,131
            constexpr int kOffPot  = kOffPar  + kParityStates;                   // 15,147
            constexpr int kOffEst  = kOffPot  + kPotMobStates;                   // 15,212
            constexpr int kOffMm   = kOffEst  + kEdgeStabStates;                 // 15,245
            constexpr int kOffOm   = kOffMm   + EvalT::kMobStates;               // 15,277
            constexpr int kBankRows = kOffOm  + EvalT::kMobStates;               // 15,309

            auto& cfg          = ctx.cfg;
            auto& rep          = ctx.rep;
            auto& train_idx    = ctx.train_idx;
            auto& train_pairs  = ctx.train_pairs;
            auto& stages       = ctx.stages;
            auto& trainer_pool = ctx.trainer_pool;
            auto& val_cache    = ctx.val_cache;
            auto& p1_st_mae    = ctx.p1_st_mae;
            const int n_stages  = ctx.n_stages;
            const int n_threads = ctx.n_threads;
            const bool use_mob  = cfg.ds_exact_mob;
            const bool use_hl   = (cfg.fm_hl_weight > 0.0f);
            const auto& tbl     = EvalT::tables();
            const auto& v5_luts = EvalT::v5_orig_canon_luts();

            auto at_merged = [&](uint64_t gidx) -> const Sample32& { return ctx.at_merged(gidx); };
            auto stage_of  = [&](int ply) noexcept -> int { return ctx.stage_of(ply); };
            auto mid22_of  = [&](int st_id) noexcept -> int { return ctx.mid22_of(st_id); };
            auto loss_grad_scalar = [&](int st_id, float pred, float target) noexcept -> float {
                return ctx.loss_grad_scalar(st_id, pred, target);
            };
            auto filter_and_weight_sample = [&](uint64_t idx, const Sample32& s, double& td, double& wt,
                                                double* hard_t = nullptr) noexcept -> bool {
                return ctx.filter_and_weight_sample(idx, s, td, wt, hard_t);
            };
            auto forward_hpf_tlin = [&](int st_id, const uint16_t eff[kNumPatterns],
                                        int dp, uint8_t par_i, uint8_t pot_i, uint8_t est_i,
                                        float out_tlin[kNumTypes], float out_glob[4]) noexcept -> float {
                const auto& st  = stages[static_cast<size_t>(st_id)];
                const int   c6  = ctx.coarse_of_st(st_id);
                const int   m22 = ctx.mid22_of(st_id);
                const bool  hf  = ctx.hier_folded;
                float sum = st.bias;
                // Global 4 scalars: surplus, parity, potmob, estab
                float sv = st.surplus[static_cast<size_t>(dp)];
                if (!hf) {
                    sv += ctx.glob_lvl.surplus[static_cast<size_t>(dp)]
                        + ctx.c6_lvls[static_cast<size_t>(c6)].surplus[static_cast<size_t>(dp)];
                    if (ctx.is_60) sv += ctx.mid22_lvls[static_cast<size_t>(m22)].surplus[static_cast<size_t>(dp)];
                }
                const size_t pi = static_cast<size_t>(kParityCanon[par_i & 15u]);
                float pv = st.parity[pi];
                float ov = st.potmob[static_cast<size_t>(pot_i)];
                float ev = st.estab[static_cast<size_t>(est_i)];
                if (!hf) {
                    pv += ctx.glob_lvl.parity[pi] + ctx.c6_lvls[static_cast<size_t>(c6)].parity[pi];
                    ov += ctx.glob_lvl.potmob[static_cast<size_t>(pot_i)] + ctx.c6_lvls[static_cast<size_t>(c6)].potmob[static_cast<size_t>(pot_i)];
                    ev += ctx.glob_lvl.estab[static_cast<size_t>(est_i)] + ctx.c6_lvls[static_cast<size_t>(c6)].estab[static_cast<size_t>(est_i)];
                    if (ctx.is_60) {
                        const auto& ml = ctx.mid22_lvls[static_cast<size_t>(m22)];
                        pv += ml.parity[pi];
                        ov += ml.potmob[static_cast<size_t>(pot_i)];
                        ev += ml.estab[static_cast<size_t>(est_i)];
                    }
                }
                out_glob[0] = sv; out_glob[1] = pv; out_glob[2] = ov; out_glob[3] = ev;
                sum += sv + pv + ov + ev;
                for (int tid = 0; tid < kNumTypes; ++tid) out_tlin[tid] = 0.0f;
                for (int p = 0; p < kNumPatterns; ++p) {
                    const uint16_t e = eff[p];
                    const uint32_t woff = tbl.w_off[static_cast<size_t>(p)] + e;
                    float val = st.w[woff];
                    if (!hf) {
                        val += ctx.glob_lvl.w[woff] + ctx.c6_lvls[static_cast<size_t>(c6)].w[woff];
                        if (ctx.is_60) val += ctx.mid22_lvls[static_cast<size_t>(m22)].w[woff];
                        if (ctx.pmap.pat_has_p[static_cast<size_t>(p)]) {
                            const uint8_t ptid = ctx.pmap.pat_tid[static_cast<size_t>(p)];
                            const uint32_t poff = ctx.pmap.pat_p_off[static_cast<size_t>(p)] + ctx.pmap.proj[ptid][e];
                            val += st.pw[poff] + ctx.glob_lvl.pw[poff] + ctx.c6_lvls[static_cast<size_t>(c6)].pw[poff];
                            if (ctx.is_60) val += ctx.mid22_lvls[static_cast<size_t>(m22)].pw[poff];
                        }
                    }
                    out_tlin[tbl.pats[static_cast<size_t>(p)].type_id] += val;
                    sum += val;
                }
                return sum;
            };

            struct RowOpt {
                float    w[kRank]{};
                float    m[kRank]{};
                float    v[kRank]{};
                uint32_t step = 0u;
            };
            struct StageV5Opt {
                float    W_sp[kSpRaw][kRank]{};
                float    m_sp[kSpRaw][kRank]{};
                float    v_sp[kSpRaw][kRank]{};
                float    bias[kRank]{};
                float    m_b[kRank]{};
                float    v_b[kRank]{};
                float    w_pos[kRank]{};
                float    m_wp[kRank]{};
                float    v_wp[kRank]{};
                float    w_neg[kRank]{};
                float    m_wn[kRank]{};
                float    v_wn[kRank]{};
                float    w_pair[kPair]{};
                float    m_wpr[kPair]{};
                float    v_wpr[kPair]{};
                float    lin_mob[32 + 32 + 65]{};
                float    m_lm[32 + 32 + 65]{};
                float    v_lm[32 + 32 + 65]{};
                uint32_t step = 0u;
            };
            static constexpr int kHlBins = 33;
            struct HlHead {
                float    W[kHlBins][kRank]{};
                float    mW[kHlBins][kRank]{};
                float    vW[kHlBins][kRank]{};
                float    b[kHlBins]{};
                float    mb[kHlBins]{};
                float    vb[kHlBins]{};
                uint32_t step = 0u;
            };

            std::vector<RowOpt> glob_rows(kBankRows);
            std::vector<std::vector<RowOpt>> bank_rows(kNBanks, std::vector<RowOpt>(kBankRows));
            std::vector<StageV5Opt> st_opt(static_cast<size_t>(n_stages));
            std::vector<HlHead> hl_heads(static_cast<size_t>(n_stages));

            // Deterministic Xavier init for embeddings (Global) & W_sp/w_pos/w_neg/w_pair
            std::mt19937_64 init_rng(cfg.seed ^ 0xE53A550055AAULL);
            auto rand_sym = [&](float amp) noexcept -> float {
                const uint64_t r = init_rng();
                const float u = static_cast<float>(r & 0xFFFFFFULL) * (2.0f / static_cast<float>(0x1000000ULL)) - 1.0f;
                return u * amp;
            };
            for (int r = 0; r < kBankRows; ++r) {
                for (int f = 0; f < kRank; ++f) {
                    glob_rows[static_cast<size_t>(r)].w[f] = rand_sym(0.08f);
                }
            }
            for (int st = 0; st < n_stages; ++st) {
                auto& so = st_opt[static_cast<size_t>(st)];
                for (int i = 0; i < kSpRaw; ++i) {
                    for (int f = 0; f < kRank; ++f) {
                        so.W_sp[i][f] = rand_sym(0.04f);
                    }
                }
                for (int f = 0; f < kRank; ++f) {
                    so.w_pos[f] = rand_sym(0.05f);
                    so.w_neg[f] = rand_sym(0.05f);
                }
                for (int p = 0; p < kPair; ++p) {
                    so.w_pair[p] = rand_sym(0.03f);
                }
            }

            // Optional LP-FT Joint FT delta on linear weights (one row per canonical pattern state isn't needed;
            // we apply directly to a tiny backup per stage so rejected stages revert cleanly).
            const bool do_joint = (cfg.fm_joint_epochs > 0);
            struct StageLinBackup {
                float bias = 0.0f;
            };
            std::vector<StageLinBackup> lin_bak;
            if (do_joint) {
                lin_bak.resize(static_cast<size_t>(n_stages));
                for (int st = 0; st < n_stages; ++st) {
                    lin_bak[static_cast<size_t>(st)].bias = stages[static_cast<size_t>(st)].bias;
                }
            }

            // Helper: extract 22 row indices into [0..kBankRows)
            auto extract_v5_rows = [&](const uint16_t eff[kNumPatterns],
                                       uint8_t dp, uint8_t par_i, uint8_t pot_i, uint8_t est_i,
                                       uint8_t mm, uint8_t om,
                                       uint32_t out_rows[22]) noexcept -> int {
                int nr = 0;
                for (int p = 0;  p < 4;  ++p) out_rows[nr++] = kOffPat + EvalT::kV5BankTypeOff[0] + v5_luts.lr[EvalT::fast_mod_6561(eff[p])];
                for (int p = 12; p < 16; ++p) out_rows[nr++] = kOffPat + EvalT::kV5BankTypeOff[1] + v5_luts.t3[EvalT::fast_mod_6561(eff[p])];
                for (int p = 32; p < 36; ++p) out_rows[nr++] = kOffPat + EvalT::kV5BankTypeOff[2] + v5_luts.lr[EvalT::fast_mod_6561(eff[p])];
                for (int p = 44; p < 46; ++p) out_rows[nr++] = kOffPat + EvalT::kV5BankTypeOff[3] + v5_luts.lr[EvalT::fast_mod_6561(eff[p])];
                for (int p = 46; p < 48; ++p) out_rows[nr++] = kOffPat + EvalT::kV5BankTypeOff[4] + v5_luts.t11[eff[p]];
                out_rows[nr++] = kOffSurp + static_cast<uint32_t>(dp);
                out_rows[nr++] = kOffPar  + static_cast<uint32_t>(kParityCanon[par_i & 15u]);
                out_rows[nr++] = kOffPot  + static_cast<uint32_t>(pot_i);
                out_rows[nr++] = kOffEst  + static_cast<uint32_t>(est_i);
                if (use_mob) {
                    out_rows[nr++] = kOffMm + static_cast<uint32_t>(mm);
                    out_rows[nr++] = kOffOm + static_cast<uint32_t>(om);
                }
                return nr;
            };

            auto pack_xsp_fp = [&](const float t_lin[kNumTypes], const float g4[4],
                                   uint8_t mm, uint8_t om, float x_sp[kSpRaw]) noexcept {
                for (int i = 0; i < kNumTypes; ++i) x_sp[i] = std::clamp(t_lin[i], -7.9f, 7.9f);
                for (int i = 0; i < 4; ++i)         x_sp[16 + i] = std::clamp(g4[i], -7.9f, 7.9f);
                if (use_mob) {
                    x_sp[20] = std::clamp((static_cast<float>(mm) * 2.0f - 24.0f) * (1.0f / 16.0f), -7.9f, 7.9f);
                    x_sp[21] = std::clamp((static_cast<float>(om) * 2.0f - 24.0f) * (1.0f / 16.0f), -7.9f, 7.9f);
                } else {
                    x_sp[20] = 0.0f;
                    x_sp[21] = 0.0f;
                }
            };

            auto forward_v5_fp = [&](int st_id, const uint32_t* rows, int nr, const float x_sp[kSpRaw],
                                     uint8_t mm, uint8_t om,
                                     float out_S[kRank], float out_sc[kRank]) noexcept -> float {
                const int b = EvalT::v5_bank_for_stage(st_id);
                const auto& bk = bank_rows[static_cast<size_t>(b)];
                const auto& so = st_opt[static_cast<size_t>(st_id)];
                for (int f = 0; f < kRank; ++f) {
                    float s = so.bias[f];
                    for (int i = 0; i < kSpRaw; ++i) s += so.W_sp[i][f] * x_sp[i];
                    out_S[f] = s;
                }
                for (int k = 0; k < nr; ++k) {
                    const uint32_t r = rows[k];
                    const float* gw = glob_rows[r].w;
                    const float* bw = bk[r].w;
                    for (int f = 0; f < kRank; ++f) out_S[f] += gw[f] + bw[f];
                }
                float res = 0.0f;
                for (int f = 0; f < kRank; ++f) {
                    const float sc = std::clamp(out_S[f], -16.0f, 16.0f);
                    out_sc[f] = sc;
                    const float w_ef = (sc >= 0.0f) ? so.w_pos[f] : so.w_neg[f];
                    res += w_ef * (sc * sc) * 0.5f;
                }
                for (int p = 0; p < kPair; ++p) {
                    const float a = (out_sc[p] > 0.0f) ? out_sc[p] : 0.0f;
                    const float c = (out_sc[p + kPair] > 0.0f) ? out_sc[p + kPair] : 0.0f;
                    res += so.w_pair[p] * (a * c) * 0.5f;
                }
                if (use_mob) {
                    const int mdiff = 32 + static_cast<int>(mm) - static_cast<int>(om);
                    res += so.lin_mob[mm] + so.lin_mob[32 + om] + so.lin_mob[64 + mdiff];
                }
                return res;
            };

            // Sparse gradient accumulator per thread (deterministic merge in tid=0..n_threads-1 order)
            struct RowGradRec {
                uint8_t  bank; // 0..3 = bank_rows, 4 = glob_rows
                uint32_t row;
                float    g[kRank];
            };
            struct StageGradAcc {
                float dW_sp[kSpRaw][kRank]{};
                float dbias[kRank]{};
                float dw_pos[kRank]{};
                float dw_neg[kRank]{};
                float dw_pair[kPair]{};
                float dlm[32 + 32 + 65]{};
                float dHlW[kHlBins][kRank]{};
                float dHlb[kHlBins]{};
                float dl_bias = 0.0f;
                bool  touched = false;
            };
            struct ThreadAcc {
                std::vector<RowGradRec>   rgrads;
                std::vector<StageGradAcc> sgrads;
                explicit ThreadAcc(int ns) : sgrads(static_cast<size_t>(ns)) {
                    rgrads.reserve(8192u);
                }
                void clear() {
                    rgrads.clear();
                    for (auto& s : sgrads) s = StageGradAcc{};
                }
            };
            std::vector<ThreadAcc> t_acc;
            t_acc.reserve(static_cast<size_t>(n_threads));
            for (int t = 0; t < n_threads; ++t) t_acc.emplace_back(n_stages);

            // AdamW sparse accumulator for rows
            std::vector<uint32_t> row_seen_stamp(static_cast<size_t>(kNBanks + 1) * kBankRows, 0u);
            std::vector<uint32_t> touched_rows;
            std::vector<std::array<float, kRank>> row_gsum(static_cast<size_t>(kNBanks + 1) * kBankRows);
            uint32_t cur_stamp = 1u;

            auto accumulate_sample = [&](int tid, int st_id, const uint32_t* rows, int nr,
                                         const float x_sp[kSpRaw], uint8_t mm, uint8_t om,
                                         const float S[kRank], const float sc[kRank],
                                         float g_res, float target_f, float wt) noexcept {
                auto& acc = t_acc[static_cast<size_t>(tid)];
                auto& sg  = acc.sgrads[static_cast<size_t>(st_id)];
                const auto& so = st_opt[static_cast<size_t>(st_id)];
                sg.touched = true;

                float dS[kRank]{};
                for (int f = 0; f < kRank; ++f) {
                    const float z = sc[f];
                    const float sq = z * z * 0.5f;
                    if (z >= 0.0f) sg.dw_pos[f] += g_res * sq;
                    else           sg.dw_neg[f] += g_res * sq;
                    if (S[f] > -16.0f && S[f] < 16.0f) {
                        const float w_ef = (z >= 0.0f) ? so.w_pos[f] : so.w_neg[f];
                        dS[f] += g_res * w_ef * z;
                    }
                }
                for (int p = 0; p < kPair; ++p) {
                    const float a = (sc[p] > 0.0f) ? sc[p] : 0.0f;
                    const float c = (sc[p + kPair] > 0.0f) ? sc[p + kPair] : 0.0f;
                    sg.dw_pair[p] += g_res * (a * c) * 0.5f;
                    if (S[p] > 0.0f && S[p] < 16.0f && c > 0.0f) {
                        dS[p] += g_res * so.w_pair[p] * c * 0.5f;
                    }
                    if (S[p + kPair] > 0.0f && S[p + kPair] < 16.0f && a > 0.0f) {
                        dS[p + kPair] += g_res * so.w_pair[p] * a * 0.5f;
                    }
                }
                // Optional HL-Gauss 33-bin auxiliary head
                if (use_hl && wt > 0.0f) {
                    const auto& hh = hl_heads[static_cast<size_t>(st_id)];
                    float logits[kHlBins];
                    float max_l = -1e30f;
                    for (int k = 0; k < kHlBins; ++k) {
                        float l = hh.b[k];
                        for (int f = 0; f < kRank; ++f) l += hh.W[k][f] * sc[f];
                        logits[k] = l;
                        if (l > max_l) max_l = l;
                    }
                    float esum = 0.0f;
                    float prob[kHlBins];
                    for (int k = 0; k < kHlBins; ++k) {
                        prob[k] = std::exp(std::clamp(logits[k] - max_l, -30.0f, 0.0f));
                        esum += prob[k];
                    }
                    const float inv_e = 1.0f / std::max(esum, 1e-12f);
                    const float hw = wt * cfg.fm_hl_weight;
                    const float tc = std::clamp(target_f, -64.0f, 64.0f);
                    float y_bin[kHlBins];
                    float y_sum = 0.0f;
                    for (int k = 0; k < kHlBins; ++k) {
                        const float c = -64.0f + 4.0f * static_cast<float>(k);
                        const float d = (c - tc) * (1.0f / 4.0f);
                        y_bin[k] = std::exp(-0.5f * d * d);
                        y_sum += y_bin[k];
                    }
                    const float inv_y = 1.0f / std::max(y_sum, 1e-12f);
                    for (int k = 0; k < kHlBins; ++k) {
                        const float gk = hw * (prob[k] * inv_e - y_bin[k] * inv_y);
                        sg.dHlb[k] += gk;
                        for (int f = 0; f < kRank; ++f) {
                            sg.dHlW[k][f] += gk * sc[f];
                            if (S[f] > -16.0f && S[f] < 16.0f) dS[f] += gk * hh.W[k][f];
                        }
                    }
                }
                if (use_mob) {
                    const int mdiff = 32 + static_cast<int>(mm) - static_cast<int>(om);
                    sg.dlm[mm]          += g_res;
                    sg.dlm[32 + om]     += g_res;
                    sg.dlm[64 + mdiff]  += g_res;
                }
                for (int f = 0; f < kRank; ++f) sg.dbias[f] += dS[f];
                for (int i = 0; i < kSpRaw; ++i) {
                    const float xi = x_sp[i];
                    if (xi == 0.0f) continue;
                    for (int f = 0; f < kRank; ++f) sg.dW_sp[i][f] += dS[f] * xi;
                }
                if (do_joint) {
                    sg.dl_bias += g_res * cfg.fm_joint_lin_lr_ratio;
                }
                const uint8_t b = static_cast<uint8_t>(EvalT::v5_bank_for_stage(st_id));
                for (int k = 0; k < nr; ++k) {
                    RowGradRec r_b{};
                    r_b.bank = b;
                    r_b.row  = rows[k];
                    for (int f = 0; f < kRank; ++f) r_b.g[f] = dS[f];
                    acc.rgrads.push_back(r_b);
                    RowGradRec r_g = r_b;
                    r_g.bank = static_cast<uint8_t>(kNBanks);
                    acc.rgrads.push_back(r_g);
                }
            };

            const int total_epochs = cfg.fm_epochs + cfg.fm_joint_epochs;
            const size_t bs = static_cast<size_t>(std::max(1024, cfg.batch_size));
            const size_t n_tr = train_idx.size();
            const size_t steps_per_ep = (n_tr + bs - 1u) / bs;
            std::vector<uint64_t> order;
            std::mt19937_64 ep_rng(cfg.seed ^ 0x51A7E53AULL);
            const size_t p_sz = train_pairs.size();
            std::vector<uint64_t> porder(train_pairs);

            for (int ep = 0; ep < total_epochs; ++ep) {
                const bool in_joint = (ep >= cfg.fm_epochs);
                const int local_ep  = in_joint ? (ep - cfg.fm_epochs) : ep;
                const int local_tot = in_joint ? cfg.fm_joint_epochs : cfg.fm_epochs;
                const float lr_s    = in_joint ? cfg.fm_joint_lr_start : cfg.fm_lr_start;
                const float lr_e    = in_joint ? cfg.fm_joint_lr_end   : cfg.fm_lr_end;
                ctx.build_epoch_order(order, ep_rng);
                if (in_joint && !porder.empty()) std::shuffle(porder.begin(), porder.end(), ep_rng);
                size_t p_cursor = 0u;

                for (size_t step_i = 0u; step_i < steps_per_ep; ++step_i) {
                    const double frac = static_cast<double>(local_ep * steps_per_ep + step_i) /
                                        static_cast<double>(std::max<size_t>(1u, static_cast<size_t>(local_tot) * steps_per_ep));
                    const float lr = lr_e + 0.5f * (lr_s - lr_e) * (1.0f + static_cast<float>(std::cos(3.14159265358979 * frac)));
                    const float inv_bs = 1.0f / static_cast<float>(bs);

                    const size_t b0 = step_i * bs;
                    const size_t b1 = std::min(b0 + bs, n_tr);
                    const size_t b_len = b1 - b0;
                    const size_t n_pr = (in_joint && cfg.fm_joint_pair_weight > 0.0f && p_sz > 0u)
                        ? std::min<size_t>(std::max<size_t>(64u, b_len / 4u), p_sz) : 0u;

                    for (int t = 0; t < n_threads; ++t) t_acc[static_cast<size_t>(t)].clear();

                    trainer_pool->run([&](int tid) {
                        uint16_t eff[kNumPatterns];
                        float t_lin[kNumTypes], g4[4], x_sp[kSpRaw], S[kRank], sc[kRank];
                        uint32_t rows[22];
                        const size_t k0 = (b_len * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                        const size_t k1 = (b_len * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                        for (size_t k = k0; k < k1; ++k) {
                            const uint64_t gidx = order[b0 + k];
                            const Sample32& s = at_merged(gidx);
                            double td = 0.0, wt = 0.0;
                            if (!filter_and_weight_sample(gidx, s, td, wt)) continue;
                            const int ply   = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                            const int st_id = stage_of(ply);
                            const uint8_t dp = static_cast<uint8_t>(std::clamp(bb::popcount(s.P), 0, kSurplusStates - 1));
                            const uint8_t pa = EvalT::quad_parity_mask(s.P, s.O);
                            const uint8_t po = EvalT::potmob_diff_idx(s.P, s.O);
                            const uint8_t es = EvalT::edge_stab_diff_idx(s.P, s.O);
                            uint8_t mm = 0u, om = 0u;
                            if (use_mob) {
                                mm = EvalT::mob_idx(bb::get_moves(s.P, s.O));
                                om = EvalT::mob_idx(bb::get_moves(s.O, s.P));
                            }
                            EvalT::extract_indices(s.P, s.O, eff);
                            const float lin = forward_hpf_tlin(st_id, eff, dp, pa, po, es, t_lin, g4);
                            pack_xsp_fp(t_lin, g4, mm, om, x_sp);
                            const int nr = extract_v5_rows(eff, dp, pa, po, es, mm, om, rows);
                            const float res = forward_v5_fp(st_id, rows, nr, x_sp, mm, om, S, sc);
                            const float pred = lin + res;
                            const float tf = static_cast<float>(td);
                            const int bk = sample_ts_bound_kind(s);
                            if ((bk == 1 && pred >= tf) || (bk == -1 && pred <= tf)) continue;
                            const float g_res = static_cast<float>(wt) * loss_grad_scalar(st_id, pred, tf);
                            accumulate_sample(tid, st_id, rows, nr, x_sp, mm, om, S, sc, g_res, tf, static_cast<float>(wt));
                        }
                        if (n_pr > 0u) {
                            const size_t pk0 = (n_pr * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                            const size_t pk1 = (n_pr * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                            uint16_t e1[kNumPatterns], e2[kNumPatterns];
                            float t1[kNumTypes], t2[kNumTypes], g41[4], g42[4], x1[kSpRaw], x2[kSpRaw];
                            float S1[kRank], S2[kRank], sc1[kRank], sc2[kRank];
                            uint32_t r1[22], r2[22];
                            for (size_t pk = pk0; pk < pk1; ++pk) {
                                const uint64_t idx = porder[(p_cursor + pk) % p_sz];
                                const Sample32& s1 = at_merged(idx);
                                const Sample32& s2 = at_merged(idx + 1ULL);
                                const int ply = std::clamp<int>(static_cast<int>(s1.ply), 0, EvalT::kNumPlies - 1);
                                const int st_id = stage_of(ply);
                                const uint8_t dp1 = static_cast<uint8_t>(std::clamp(bb::popcount(s1.P), 0, kSurplusStates - 1));
                                const uint8_t dp2 = static_cast<uint8_t>(std::clamp(bb::popcount(s2.P), 0, kSurplusStates - 1));
                                const uint8_t pa1 = EvalT::quad_parity_mask(s1.P, s1.O);
                                const uint8_t po1 = EvalT::potmob_diff_idx(s1.P, s1.O);
                                const uint8_t es1 = EvalT::edge_stab_diff_idx(s1.P, s1.O);
                                const uint8_t pa2 = EvalT::quad_parity_mask(s2.P, s2.O);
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
                                const float l1 = forward_hpf_tlin(st_id, e1, dp1, pa1, po1, es1, t1, g41);
                                const float l2 = forward_hpf_tlin(st_id, e2, dp2, pa2, po2, es2, t2, g42);
                                pack_xsp_fp(t1, g41, mm1, om1, x1);
                                pack_xsp_fp(t2, g42, mm2, om2, x2);
                                const int nr1 = extract_v5_rows(e1, dp1, pa1, po1, es1, mm1, om1, r1);
                                const int nr2 = extract_v5_rows(e2, dp2, pa2, po2, es2, mm2, om2, r2);
                                const float p1v = l1 + forward_v5_fp(st_id, r1, nr1, x1, mm1, om1, S1, sc1);
                                const float p2v = l2 + forward_v5_fp(st_id, r2, nr2, x2, mm2, om2, S2, sc2);
                                const float sg1 = ((s1.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0f : 1.0f;
                                const float sg2 = ((s2.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0f : 1.0f;
                                const float y_sign = (s1.root_q_q8 > s2.root_q_q8) ? 1.0f : -1.0f;
                                const float pw = cfg.fm_joint_pair_weight * ((ply >= 24 && ply <= 44) ? 1.5f : 1.0f);
                                float gp1 = 0.0f, gp2 = 0.0f;
                                if (cfg.use_rcr_pair) {
                                    const float tau = static_cast<float>(detail::band_schedule(mid22_of(st_id) >> 1).wdl_tau);
                                    float gu1 = 0.0f, gu2 = 0.0f;
                                    eval_rcr_pair_grad(sg1 * p1v, sg2 * p2v,
                                                       static_cast<float>(q8_to_discs(s1.root_q_q8)),
                                                       static_cast<float>(q8_to_discs(s2.root_q_q8)),
                                                       tau, pw, gu1, gu2);
                                    gp1 = gu1 * sg1;
                                    gp2 = gu2 * sg2;
                                } else {
                                    const float dy_t = std::clamp(std::abs(static_cast<float>(s1.root_q_q8 - s2.root_q_q8)) / 256.0f, 1.0f, 6.0f);
                                    const float margin = y_sign * (sg1 * p1v - sg2 * p2v);
                                    float pl = 0.0f, pg = 0.0f, ph = 0.0f;
                                    eval_bounded_pair_loss(margin, dy_t, pw, cfg.pcg_pair_delta, cfg.pcg_pair_over_eps, pl, pg, ph);
                                    gp1 =  pg * y_sign * sg1;
                                    gp2 = -pg * y_sign * sg2;
                                }
                                accumulate_sample(tid, st_id, r1, nr1, x1, mm1, om1, S1, sc1, gp1, 0.0f, 0.0f);
                                accumulate_sample(tid, st_id, r2, nr2, x2, mm2, om2, S2, sc2, gp2, 0.0f, 0.0f);
                            }
                        }
                    });
                    p_cursor += n_pr;

                    // Deterministic merge in tid = 0..n_threads-1 order (1T == 4T byte-identical)
                    ++cur_stamp;
                    if (cur_stamp == 0u) {
                        std::fill(row_seen_stamp.begin(), row_seen_stamp.end(), 0u);
                        cur_stamp = 1u;
                    }
                    touched_rows.clear();
                    for (int t = 0; t < n_threads; ++t) {
                        for (const auto& rec : t_acc[static_cast<size_t>(t)].rgrads) {
                            const uint32_t gid = static_cast<uint32_t>(rec.bank) * kBankRows + rec.row;
                            if (row_seen_stamp[gid] != cur_stamp) {
                                row_seen_stamp[gid] = cur_stamp;
                                touched_rows.push_back(gid);
                                row_gsum[gid].fill(0.0f);
                            }
                            for (int f = 0; f < kRank; ++f) row_gsum[gid][f] += rec.g[f];
                        }
                    }
                    const float wd = cfg.fm_l2_reg;
                    for (uint32_t gid : touched_rows) {
                        const uint32_t b   = gid / kBankRows;
                        const uint32_t row = gid % kBankRows;
                        RowOpt& ro = (b < kNBanks) ? bank_rows[b][row] : glob_rows[row];
                        const float row_wd = (b < kNBanks) ? (wd * 2.0f) : wd;
                        ro.step += 1u;
                        const float bc1 = static_cast<float>(1.0 / (1.0 - std::pow(0.9, static_cast<double>(ro.step))));
                        const float bc2 = static_cast<float>(1.0 / (1.0 - std::pow(0.999, static_cast<double>(ro.step))));
                        for (int f = 0; f < kRank; ++f) {
                            const float g = row_gsum[gid][f] * inv_bs;
                            ro.m[f] = 0.9f * ro.m[f] + 0.1f * g;
                            ro.v[f] = 0.999f * ro.v[f] + 0.001f * g * g;
                            const float mhat = ro.m[f] * bc1;
                            const float vhat = ro.v[f] * bc2;
                            ro.w[f] = std::clamp(ro.w[f] * (1.0f - lr * row_wd) - lr * mhat / (std::sqrt(vhat) + 1.0e-6f), -1.98f, 1.98f);
                        }
                    }

                    for (int st = 0; st < n_stages; ++st) {
                        StageGradAcc mrg{};
                        for (int t = 0; t < n_threads; ++t) {
                            const auto& sg = t_acc[static_cast<size_t>(t)].sgrads[static_cast<size_t>(st)];
                            if (!sg.touched) continue;
                            mrg.touched = true;
                            for (int i = 0; i < kSpRaw; ++i)
                                for (int f = 0; f < kRank; ++f) mrg.dW_sp[i][f] += sg.dW_sp[i][f];
                            for (int f = 0; f < kRank; ++f) {
                                mrg.dbias[f]  += sg.dbias[f];
                                mrg.dw_pos[f] += sg.dw_pos[f];
                                mrg.dw_neg[f] += sg.dw_neg[f];
                            }
                            for (int p = 0; p < kPair; ++p) mrg.dw_pair[p] += sg.dw_pair[p];
                            for (int k = 0; k < 129; ++k)   mrg.dlm[k] += sg.dlm[k];
                            if (use_hl) {
                                for (int b = 0; b < kHlBins; ++b) {
                                    mrg.dHlb[b] += sg.dHlb[b];
                                    for (int f = 0; f < kRank; ++f) mrg.dHlW[b][f] += sg.dHlW[b][f];
                                }
                            }
                            mrg.dl_bias += sg.dl_bias;
                        }
                        if (!mrg.touched) continue;
                        auto& so = st_opt[static_cast<size_t>(st)];
                        so.step += 1u;
                        const float bc1 = static_cast<float>(1.0 / (1.0 - std::pow(0.9, static_cast<double>(so.step))));
                        const float bc2 = static_cast<float>(1.0 / (1.0 - std::pow(0.999, static_cast<double>(so.step))));
                        auto upd = [&](float& p, float& m, float& v, float g_raw, float w_d, float lim) noexcept {
                            const float g = g_raw * inv_bs;
                            m = 0.9f * m + 0.1f * g;
                            v = 0.999f * v + 0.001f * g * g;
                            p = std::clamp(p * (1.0f - lr * w_d) - lr * (m * bc1) / (std::sqrt(v * bc2) + 1.0e-6f), -lim, lim);
                        };
                        for (int i = 0; i < kSpRaw; ++i)
                            for (int f = 0; f < kRank; ++f) upd(so.W_sp[i][f], so.m_sp[i][f], so.v_sp[i][f], mrg.dW_sp[i][f], wd, 1.98f);
                        for (int f = 0; f < kRank; ++f) {
                            upd(so.bias[f],  so.m_b[f],  so.v_b[f],  mrg.dbias[f],  0.0f, 15.0f);
                            upd(so.w_pos[f], so.m_wp[f], so.v_wp[f], mrg.dw_pos[f], wd,   3.99f);
                            upd(so.w_neg[f], so.m_wn[f], so.v_wn[f], mrg.dw_neg[f], wd,   3.99f);
                        }
                        for (int p = 0; p < kPair; ++p) upd(so.w_pair[p], so.m_wpr[p], so.v_wpr[p], mrg.dw_pair[p], wd, 3.99f);
                        if (use_mob) {
                            for (int k = 0; k < 129; ++k) upd(so.lin_mob[k], so.m_lm[k], so.v_lm[k], mrg.dlm[k], wd, 31.5f);
                        }
                        if (use_hl) {
                            auto& hh = hl_heads[static_cast<size_t>(st)];
                            hh.step += 1u;
                            const float hbc1 = static_cast<float>(1.0 / (1.0 - std::pow(0.9, static_cast<double>(hh.step))));
                            const float hbc2 = static_cast<float>(1.0 / (1.0 - std::pow(0.999, static_cast<double>(hh.step))));
                            for (int b = 0; b < kHlBins; ++b) {
                                const float gb = mrg.dHlb[b] * inv_bs;
                                hh.mb[b] = 0.9f * hh.mb[b] + 0.1f * gb;
                                hh.vb[b] = 0.999f * hh.vb[b] + 0.001f * gb * gb;
                                hh.b[b] = std::clamp(hh.b[b] - lr * (hh.mb[b] * hbc1) / (std::sqrt(hh.vb[b] * hbc2) + 1.0e-6f), -8.0f, 8.0f);
                                for (int f = 0; f < kRank; ++f) {
                                    const float gw = mrg.dHlW[b][f] * inv_bs;
                                    hh.mW[b][f] = 0.9f * hh.mW[b][f] + 0.1f * gw;
                                    hh.vW[b][f] = 0.999f * hh.vW[b][f] + 0.001f * gw * gw;
                                    hh.W[b][f] = std::clamp(hh.W[b][f] - lr * (hh.mW[b][f] * hbc1) / (std::sqrt(hh.vW[b][f] * hbc2) + 1.0e-6f), -4.0f, 4.0f);
                                }
                            }
                        }
                        if (in_joint) {
                            stages[static_cast<size_t>(st)].bias = std::clamp(
                                stages[static_cast<size_t>(st)].bias - lr * std::clamp(mrg.dl_bias * inv_bs, -2.0f, 2.0f),
                                -31.5f, 31.5f);
                        }
                    }
                }
            }

            // Per-stage validation gating (enable iff v5_st_mae <= p1_st_mae + 0.001)
            std::vector<std::vector<double>>   t_vabs(static_cast<size_t>(n_threads), std::vector<double>(static_cast<size_t>(n_stages), 0.0));
            std::vector<std::vector<uint64_t>> t_vn(static_cast<size_t>(n_threads),   std::vector<uint64_t>(static_cast<size_t>(n_stages), 0u));
            const size_t vc_n = val_cache.size();
            trainer_pool->run([&](int tid) {
                float t_lin[kNumTypes], g4[4], x_sp[kSpRaw], S[kRank], sc[kRank];
                uint32_t rows[22];
                const size_t i0 = (vc_n * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                const size_t i1 = (vc_n * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                for (size_t i = i0; i < i1; ++i) {
                    const auto& vc = val_cache[i];
                    const int st_id = static_cast<int>(vc.stage);
                    const float lin = forward_hpf_tlin(st_id, vc.eff, vc.dp, vc.pmask, vc.pot_i, vc.stab_i, t_lin, g4);
                    pack_xsp_fp(t_lin, g4, vc.my_mob, vc.opp_mob, x_sp);
                    const int nr = extract_v5_rows(vc.eff, vc.dp, vc.pmask, vc.pot_i, vc.stab_i, vc.my_mob, vc.opp_mob, rows);
                    const float pred = lin + forward_v5_fp(st_id, rows, nr, x_sp, vc.my_mob, vc.opp_mob, S, sc);
                    t_vabs[static_cast<size_t>(tid)][static_cast<size_t>(st_id)] += std::abs(static_cast<double>(pred) - vc.target);
                    t_vn[static_cast<size_t>(tid)][static_cast<size_t>(st_id)]   += 1u;
                }
            });

            std::vector<uint8_t> st_en(static_cast<size_t>(n_stages), 0u);
            int en_cnt = 0;
            double tot_abs = 0.0;
            uint64_t tot_n = 0u;
            for (int st = 0; st < n_stages; ++st) {
                double sa = 0.0;
                uint64_t sn = 0u;
                for (int t = 0; t < n_threads; ++t) {
                    sa += t_vabs[static_cast<size_t>(t)][static_cast<size_t>(st)];
                    sn += t_vn[static_cast<size_t>(t)][static_cast<size_t>(st)];
                }
                tot_abs += sa;
                tot_n   += sn;
                const double st_mae = (sn > 0u) ? (sa / static_cast<double>(sn)) : 1e9;
                if (sn > 0u && st_mae <= p1_st_mae[static_cast<size_t>(st)] + 0.001) {
                    st_en[static_cast<size_t>(st)] = 1u;
                    ++en_cnt;
                } else {
                    st_opt[static_cast<size_t>(st)] = StageV5Opt{};
                    if (do_joint) {
                        stages[static_cast<size_t>(st)].bias = lin_bak[static_cast<size_t>(st)].bias;
                    }
                }
            }
            rep.fm_stages_enabled = en_cnt;
            rep.fm_val_mae_discs  = (tot_n > 0u) ? (tot_abs / static_cast<double>(tot_n)) : 0.0;
            if (do_joint) rep.fm_joint_val_mae_discs = rep.fm_val_mae_discs;

            if (en_cnt <= 0) return;

            // Export quantized HybridV5Table
            auto v5_ptr = std::make_unique<typename EvalT::HybridV5Table>();
            auto& v5 = *v5_ptr;
            v5.enabled       = 1u;
            v5.use_exact_mob = use_mob ? 1u : 0u;
            for (int st = 0; st < n_stages; ++st) v5.stage_enabled[st] = st_en[static_cast<size_t>(st)];

            auto q_v = [](float x) noexcept -> int8_t {
                return static_cast<int8_t>(std::clamp<long>(
                    std::lround(static_cast<double>(x) * EvalT::kFmScaleV), -127L, 127L));
            };
            for (int b = 0; b < kNBanks; ++b) {
                auto& bk = v5.banks[b];
                const auto& br = bank_rows[static_cast<size_t>(b)];
                for (int r = 0; r < EvalT::kV5BankTotalPatStates; ++r) {
                    for (int f = 0; f < kRank; ++f) bk.v_pat[r][f] = q_v(glob_rows[r].w[f] + br[r].w[f]);
                }
                for (int i = 0; i < kSurplusStates; ++i)
                    for (int f = 0; f < kRank; ++f) bk.v_surplus[i][f] = q_v(glob_rows[kOffSurp + i].w[f] + br[kOffSurp + i].w[f]);
                for (int i = 0; i < kParityStates; ++i)
                    for (int f = 0; f < kRank; ++f) bk.v_parity[i][f] = q_v(glob_rows[kOffPar + kParityCanon[i]].w[f] + br[kOffPar + kParityCanon[i]].w[f]);
                for (int i = 0; i < kPotMobStates; ++i)
                    for (int f = 0; f < kRank; ++f) bk.v_potmob[i][f] = q_v(glob_rows[kOffPot + i].w[f] + br[kOffPot + i].w[f]);
                for (int i = 0; i < kEdgeStabStates; ++i)
                    for (int f = 0; f < kRank; ++f) bk.v_estab[i][f] = q_v(glob_rows[kOffEst + i].w[f] + br[kOffEst + i].w[f]);
                if (use_mob) {
                    for (int i = 0; i < EvalT::kMobStates; ++i) {
                        for (int f = 0; f < kRank; ++f) {
                            bk.v_mymob[i][f]  = q_v(glob_rows[kOffMm + i].w[f] + br[kOffMm + i].w[f]);
                            bk.v_oppmob[i][f] = q_v(glob_rows[kOffOm + i].w[f] + br[kOffOm + i].w[f]);
                        }
                    }
                }
            }
            for (int st = 0; st < n_stages; ++st) {
                const auto& so = st_opt[static_cast<size_t>(st)];
                auto& sv = v5.stages[st];
                for (int i = 0; i < kSpRaw; ++i) {
                    const int ig = i >> 2;
                    const int il = i & 3;
                    for (int f = 0; f < kRank; ++f) {
                        const int og = f >> 2;
                        const int o  = f & 3;
                        sv.w_sp_packed[og][ig][o * 4 + il] = static_cast<int8_t>(std::clamp<long>(
                            std::lround(static_cast<double>(so.W_sp[i][f]) * EvalT::kV5SpScaleW), -127L, 127L));
                    }
                }
                for (int f = 0; f < kRank; ++f) {
                    sv.bias[f]  = static_cast<int16_t>(std::clamp<long>(
                        std::lround(static_cast<double>(so.bias[f]) * EvalT::kFmScaleV), -1024L, 1024L));
                    sv.w_pos[f] = static_cast<int16_t>(std::clamp<long>(
                        std::lround(static_cast<double>(so.w_pos[f]) * EvalT::kFmScaleAlpha), -4096L, 4096L));
                    sv.w_neg[f] = static_cast<int16_t>(std::clamp<long>(
                        std::lround(static_cast<double>(so.w_neg[f]) * EvalT::kFmScaleAlpha), -4096L, 4096L));
                }
                for (int p = 0; p < kPair; ++p) {
                    sv.w_pair[p] = static_cast<int16_t>(std::clamp<long>(
                        std::lround(static_cast<double>(so.w_pair[p]) * EvalT::kFmScaleAlpha), -4096L, 4096L));
                }
                if (use_mob) {
                    auto q_mob = [](float x) noexcept -> int16_t {
                        return static_cast<int16_t>(std::clamp<long>(
                            std::lround(static_cast<double>(x) * EvalT::kWeightScaleQ3), -32767L, 32767L));
                    };
                    for (int m = 0; m < EvalT::kMobStates; ++m) {
                        sv.lin_mymob[m]  = q_mob(so.lin_mob[m]);
                        sv.lin_oppmob[m] = q_mob(so.lin_mob[32 + m]);
                    }
                    for (int d = 0; d < EvalT::kMobDiffStates; ++d) {
                        sv.lin_mob_diff[d] = q_mob(so.lin_mob[64 + d]);
                    }
                }
            }
            EvalT::symmetrize_hybrid_v5(v5);
            ctx.built_v5     = std::move(v5_ptr);
            ctx.has_built_v5 = true;
        } else {
            (void)ctx;
        }
    }
