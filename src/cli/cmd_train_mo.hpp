// Responsibility: Move-ordering trainer CLI commands (cmd_train_eg_mo_v3, cmd_train_mid_mo, cmd_train_eg_mo).
// Complete function units only; brace balance = 0.

inline int cmd_train_eg_mo_v3(const ArgParser& ap) {
    const std::string ring_v2_p       = ap.get_str("--ring-v2", "");
    const std::string ring_v2_extra_p = ap.get_str("--ring-v2-extra", "");
    const uint64_t    ring_cap        = ap.get_u64("--ring-cap", 50000000ULL);
    const std::string out_path        = ap.get_str("--out", "eg_mo_v3.egmo");
    const int         num_stages      = (ap.get_int("--v3-stages", 1) == 2) ? 2 : 1;
    const uint64_t    max_samples     = std::max<uint64_t>(256ULL, ap.get_u64("--max-samples", 2500000ULL));
    const int         epochs          = std::clamp(ap.get_int("--epochs", 30), 1, 500);
    const double      base_lr         = std::clamp(ap.get_double("--lr", 0.08), 1e-4, 2.0);
    const double      huber_delta     = std::clamp(ap.get_double("--huber-delta", 4.0), 0.5, 32.0);
    const int         nthreads        = std::max(1, ap.get_int("--threads", 4));

    if (ring_v2_p.empty()) {
        std::fprintf(stderr, "Error: train-eg-mo --v3 requires --ring-v2 <path>\n");
        return 1;
    }
    if (!safe_create_parent_dir(out_path)) return 1;

    const uint64_t v2_cap = ap.has_flag("--ring-cap") ? ring_cap : 0ULL;
    std::vector<std::string> ring_paths;
    ring_paths.push_back(ring_v2_p);
    if (!ring_v2_extra_p.empty()) {
        ring_paths.push_back(ring_v2_extra_p);
    }

    constexpr int kStates = p2c::eval::EndgameMoEval::kV3NumStates;
    constexpr int kPats   = p2c::eval::EndgameMoEval::kV3NumPatterns;
    const auto& tbl  = p2c::eval::EndgameMoEval::tables_v3();
    const auto& cmap = tbl.canon_map;
    const auto& po   = tbl.pat_offset;

    struct alignas(32) CompactSampleV3 {
        uint16_t local_c[kPats];
        int8_t   y_q2;
        uint8_t  empties;
        uint8_t  weight_q6;
        uint8_t  pad;
    };
    static_assert(sizeof(CompactSampleV3) == 32, "CompactSampleV3 must be 32 bytes");

    constexpr size_t kMaxVal = 100000u;
    std::vector<CompactSampleV3> train_samples;
    std::vector<CompactSampleV3> val_samples;
    train_samples.reserve(static_cast<size_t>(std::min<uint64_t>(max_samples, 2500000ULL)));
    val_samples.reserve(std::min<size_t>(kMaxVal, 100000u));

    std::unordered_set<uint64_t> seen_keys;
    seen_keys.reserve(static_cast<size_t>(std::min<uint64_t>(max_samples + kMaxVal, 2600000ULL)));

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t scanned_total = 0;
    uint64_t outliers_skipped = 0;

    for (size_t ri = 0; ri < ring_paths.size(); ++ri) {
        const auto& rpath = ring_paths[ri];
        if (train_samples.size() >= max_samples && val_samples.size() >= kMaxVal) break;

        const uint64_t rcap = (ri == 0) ? v2_cap : 0ULL;
        p2c::train::MmapRingBufferV2 ring;
        if (!ring.open(rpath, rcap, false, true) || ring.size() == 0) {
            std::fprintf(stderr, "Error: v2 ring buffer '%s' missing or empty\n", rpath.c_str());
            return 1;
        }
        const uint64_t rsz = ring.size();
        for (uint64_t k = rsz; k > 0ULL; --k) {
            if (train_samples.size() >= max_samples && val_samples.size() >= kMaxVal) break;
            ++scanned_total;
            const auto& s = ring.at_logical(k - 1ULL);
            if (s.weight_q8 == 0u || (s.flags & p2c::S32_IS_LEAF_RESEARCH) != 0u) continue;
            const int ts_bk = p2c::train::sample_ts_bound_kind(s);
            if (ts_bk == 1 || ts_bk == -1) continue;
            const int emp = 64 - p2c::bb::popcount(s.P | s.O);
            if (emp < 10 || emp > 28) continue;

            const uint64_t key = p2c::hash_board_d4_canonical(s.P, s.O);
            const bool is_val = ((key % 20ULL) == 0ULL);
            if (is_val) {
                if (val_samples.size() >= kMaxVal) continue;
            } else {
                if (train_samples.size() >= max_samples) continue;
            }

            const bool is_exact = ((s.flags & p2c::S32_ENDGAME_EXACT) != 0u) || (s.depth_eff >= 64u);
            double y = 0.0;
            if (is_exact || emp <= 20) {
                y = std::clamp(p2c::q8_to_discs(s.td_anchor_q8), -64.0, 64.0);
            } else {
                const double leaf_d = std::clamp(p2c::q8_to_discs(s.leaf_val_q8), -64.0, 64.0);
                const double td_d   = std::clamp(p2c::q8_to_discs(s.td_anchor_q8), -64.0, 64.0);
                const bool is_offpol = (s.flags & p2c::S32_OFFPOLICY_TRUNC) != 0u;
                if (!is_offpol && std::abs(leaf_d - td_d) > 14.0) {
                    ++outliers_skipped;
                    continue;
                }
                y = is_offpol ? leaf_d : (0.7 * leaf_d + 0.3 * td_d);
            }

            if (!seen_keys.insert(key).second) continue;

            uint32_t off[kPats];
            p2c::eval::EndgameMoEval::compute_offsets_v3(s.P, s.O, off);
            CompactSampleV3 cs{};
            for (int p = 0; p < kPats; ++p) {
                cs.local_c[p] = static_cast<uint16_t>(cmap[off[p]] - po[static_cast<size_t>(p)]);
            }
            cs.y_q2 = static_cast<int8_t>(std::clamp<long>(std::lround(y * 2.0), -127L, 127L));
            cs.empties = static_cast<uint8_t>(emp);
            const double w_band = (emp >= 12 && emp <= 24) ? 1.0 : 0.5;
            const double close_w = 1.0 / (1.0 + (y / 16.0) * (y / 16.0));
            cs.weight_q6 = static_cast<uint8_t>(std::clamp<long>(std::lround(w_band * close_w * 64.0), 1L, 255L));
            cs.pad = 0u;

            if (is_val) {
                val_samples.push_back(cs);
            } else {
                train_samples.push_back(cs);
            }
        }
    }

    if (train_samples.size() < 64u) {
        std::fprintf(stderr, "Error: insufficient endgame [10..28] samples (train=%zu, val=%zu)\n",
                     train_samples.size(), val_samples.size());
        return 1;
    }

    const double extract_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("TrainEgMo v3 (stages=%d): train=%zu val=%zu (scanned=%llu, outliers=%llu, %.2fs)\n",
                num_stages, train_samples.size(), val_samples.size(),
                static_cast<unsigned long long>(scanned_total),
                static_cast<unsigned long long>(outliers_skipped),
                extract_sec);

    const size_t total_w = static_cast<size_t>(num_stages) * static_cast<size_t>(kStates);
    std::vector<float> w_fp(total_w, 0.0f);
    std::vector<float> g2_fp(total_w, 0.0f);
    struct alignas(64) ParityBias {
        float b  = 0.0f;
        float g2 = 0.0f;
    };
    ParityBias pb[2]{};

    const float lr_f    = static_cast<float>(base_lr);
    const float delta_f = static_cast<float>(huber_delta);
    constexpr float kL2 = 1e-5f;

    auto eval_val_fp = [&](double& out_mae, double& out_rmse) {
        if (val_samples.empty()) { out_mae = 0.0; out_rmse = 0.0; return; }
        double abs_s = 0.0, sq_s = 0.0;
        for (const auto& s : val_samples) {
            const int par   = s.empties & 1;
            const int stage = (num_stages == 2) ? par : 0;
            const float* w  = w_fp.data() + static_cast<size_t>(stage) * static_cast<size_t>(kStates);
            float pred = pb[par].b;
            for (int p = 0; p < kPats; ++p) {
                pred += w[po[static_cast<size_t>(p)] + s.local_c[p]];
            }
            const double d = static_cast<double>(pred) - static_cast<double>(s.y_q2) * 0.5;
            abs_s += std::abs(d);
            sq_s  += d * d;
        }
        const double inv = 1.0 / static_cast<double>(val_samples.size());
        out_mae  = abs_s * inv;
        out_rmse = std::sqrt(sq_s * inv);
    };

    const bool parallel_parity = (num_stages == 2 && nthreads >= 2);
    const bool use_minibatch   = (num_stages == 1);
    const int  mb_threads      = std::max(1, nthreads);
    std::vector<uint32_t> order;
    std::vector<uint32_t> order_par[2];
    if (parallel_parity) {
        for (size_t i = 0; i < train_samples.size(); ++i) {
            order_par[train_samples[i].empties & 1].push_back(static_cast<uint32_t>(i));
        }
    } else {
        order.resize(train_samples.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<uint32_t>(i);
    }

    struct MbGradBuf {
        std::vector<uint32_t> idx;
        std::vector<float>    val;
        std::vector<uint8_t>  par;
    };
    std::unique_ptr<p2c::train::detail::LocalTrainerPool> mb_pool;
    std::vector<MbGradBuf> mb_bufs;
    std::vector<uint32_t>  mb_stamps;
    std::vector<double>    mb_acc;
    std::vector<uint32_t>  mb_cnt;
    std::vector<uint32_t>  mb_touched;
    uint32_t               mb_gen = 0u;
    if (use_minibatch) {
        if (mb_threads >= 2) {
            mb_pool = std::make_unique<p2c::train::detail::LocalTrainerPool>(mb_threads);
        }
        mb_bufs.resize(static_cast<size_t>(mb_threads));
        mb_stamps.assign(static_cast<size_t>(kStates), 0u);
        mb_acc.assign(static_cast<size_t>(kStates), 0.0);
        mb_cnt.assign(static_cast<size_t>(kStates), 0u);
        mb_touched.reserve(4096u);
    }

    auto run_order = [&](const std::vector<uint32_t>& ord_vec) {
        for (uint32_t sidx : ord_vec) {
            const auto& s = train_samples[sidx];
            const int par   = s.empties & 1;
            const int stage = (num_stages == 2) ? par : 0;
            float* w  = w_fp.data() + static_cast<size_t>(stage) * static_cast<size_t>(kStates);
            float* g2 = g2_fp.data() + static_cast<size_t>(stage) * static_cast<size_t>(kStates);

            float pred = pb[par].b;
            for (int p = 0; p < kPats; ++p) {
                pred += w[po[static_cast<size_t>(p)] + s.local_c[p]];
            }
            const float y     = static_cast<float>(s.y_q2) * 0.5f;
            const float w_s   = static_cast<float>(s.weight_q6) * (1.0f / 64.0f);
            const float diff  = pred - y;
            const float adiff = std::abs(diff);
            const float h_g   = (adiff <= delta_f) ? diff : (diff > 0.0f ? delta_f : -delta_f);
            const float g_b   = w_s * h_g;

            const float gb2 = pb[par].g2 + g_b * g_b;
            pb[par].g2 = gb2;
            pb[par].b -= lr_f * g_b / std::sqrt(gb2 + 1e-6f);

            for (int p = 0; p < kPats; ++p) {
                const uint32_t idx = po[static_cast<size_t>(p)] + s.local_c[p];
                const float wi  = w[idx];
                const float gi  = g_b + kL2 * wi;
                const float acc = g2[idx] + gi * gi;
                g2[idx] = acc;
                w[idx]  = wi - lr_f * gi / std::sqrt(acc + 1e-6f);
            }
        }
    };

    const auto t_train0 = std::chrono::steady_clock::now();
    for (int ep = 1; ep <= epochs; ++ep) {
        const uint64_t seed = 0xE6300300ULL + static_cast<uint64_t>(ep) * 0x9E3779B97F4A7C15ULL;
        if (parallel_parity) {
            std::mt19937_64 rng0(seed);
            std::mt19937_64 rng1(seed ^ 0xD1B54A32D192ED03ULL);
            std::shuffle(order_par[0].begin(), order_par[0].end(), rng0);
            std::shuffle(order_par[1].begin(), order_par[1].end(), rng1);
            std::thread th1([&]() { run_order(order_par[1]); });
            run_order(order_par[0]);
            th1.join();
        } else if (use_minibatch) {
            std::mt19937_64 rng(seed);
            std::shuffle(order.begin(), order.end(), rng);
            constexpr size_t kMbSize = 2048u;
            const size_t N_ord = order.size();
            float* const w  = w_fp.data();
            float* const g2 = g2_fp.data();
            for (size_t b0 = 0; b0 < N_ord; b0 += kMbSize) {
                const size_t bs = std::min(kMbSize, N_ord - b0);
                auto eval_mb_chunk = [&](int tid) {
                    auto& tb = mb_bufs[static_cast<size_t>(tid)];
                    tb.idx.clear();
                    tb.val.clear();
                    tb.par.clear();
                    const size_t i0 = (bs * static_cast<size_t>(tid)) / static_cast<size_t>(mb_threads);
                    const size_t i1 = (bs * static_cast<size_t>(tid + 1)) / static_cast<size_t>(mb_threads);
                    for (size_t i = i0; i < i1; ++i) {
                        const auto& s = train_samples[order[b0 + i]];
                        const int par = s.empties & 1;
                        float pred = pb[par].b;
                        uint32_t offs[kPats];
                        for (int p = 0; p < kPats; ++p) {
                            const uint32_t idx = po[static_cast<size_t>(p)] + s.local_c[p];
                            offs[p] = idx;
                            pred += w[idx];
                        }
                        const float y     = static_cast<float>(s.y_q2) * 0.5f;
                        const float w_s   = static_cast<float>(s.weight_q6) * (1.0f / 64.0f);
                        const float diff  = pred - y;
                        const float adiff = std::abs(diff);
                        const float h_g   = (adiff <= delta_f) ? diff : (diff > 0.0f ? delta_f : -delta_f);
                        const float g_b   = w_s * h_g;
                        tb.par.push_back(static_cast<uint8_t>(par));
                        for (int p = 0; p < kPats; ++p) {
                            tb.idx.push_back(offs[p]);
                            tb.val.push_back(g_b);
                        }
                    }
                };
                if (mb_threads >= 2) mb_pool->run(eval_mb_chunk);
                else eval_mb_chunk(0);

                double gbs[2]{0.0, 0.0};
                uint32_t bcnts[2]{0u, 0u};
                for (int t = 0; t < mb_threads; ++t) {
                    const auto& tb = mb_bufs[static_cast<size_t>(t)];
                    for (size_t j = 0; j < tb.par.size(); ++j) {
                        const int par = static_cast<int>(tb.par[j]);
                        gbs[par] += static_cast<double>(tb.val[j * static_cast<size_t>(kPats)]);
                        ++bcnts[par];
                    }
                }
                for (int par = 0; par < 2; ++par) {
                    if (bcnts[par] == 0u) continue;
                    const float g_mean = static_cast<float>(gbs[par] / static_cast<double>(bcnts[par]));
                    const float gb2 = pb[par].g2 + g_mean * g_mean;
                    pb[par].g2 = gb2;
                    pb[par].b -= lr_f * g_mean / std::sqrt(gb2 + 1e-6f);
                }

                if (++mb_gen == 0u) {
                    std::fill(mb_stamps.begin(), mb_stamps.end(), 0u);
                    mb_gen = 1u;
                }
                mb_touched.clear();
                for (int t = 0; t < mb_threads; ++t) {
                    const auto& tb = mb_bufs[static_cast<size_t>(t)];
                    const size_t m = tb.idx.size();
                    for (size_t k = 0; k < m; ++k) {
                        const uint32_t idx = tb.idx[k];
                        if (mb_stamps[idx] != mb_gen) {
                            mb_stamps[idx] = mb_gen;
                            mb_acc[idx]    = static_cast<double>(tb.val[k]);
                            mb_cnt[idx]    = 1u;
                            mb_touched.push_back(idx);
                        } else {
                            mb_acc[idx] += static_cast<double>(tb.val[k]);
                            ++mb_cnt[idx];
                        }
                    }
                }
                for (uint32_t idx : mb_touched) {
                    const float wi  = w[idx];
                    const float gi  = static_cast<float>(mb_acc[idx] / static_cast<double>(mb_cnt[idx])) + kL2 * wi;
                    const float acc = g2[idx] + gi * gi;
                    g2[idx] = acc;
                    w[idx]  = wi - lr_f * gi / std::sqrt(acc + 1e-6f);
                }
            }
        } else {
            std::mt19937_64 rng(seed);
            std::shuffle(order.begin(), order.end(), rng);
            run_order(order);
        }

        if (ep == 1 || ep == epochs || (ep % 5) == 0) {
            double mae = 0.0, rmse = 0.0;
            eval_val_fp(mae, rmse);
            std::printf("  [ep %2d/%2d] val_MAE=%.3f val_RMSE=%.3f bias=[%.3f, %.3f]\n",
                        ep, epochs, mae, rmse, pb[0].b, pb[1].b);
        }
    }

    p2c::eval::EndgameMoEval mo;
    mo.init_v3(num_stages);
    mo.bias_v3[0] = static_cast<int32_t>(std::lround(static_cast<double>(pb[0].b) * 8.0));
    mo.bias_v3[1] = static_cast<int32_t>(std::lround(static_cast<double>(pb[1].b) * 8.0));
    for (int st = 0; st < num_stages; ++st) {
        const float* src_w = w_fp.data() + static_cast<size_t>(st) * static_cast<size_t>(kStates);
        int8_t* dst_w = mo.weights_v3.data() + static_cast<size_t>(st) * static_cast<size_t>(kStates);
        for (int s = 0; s < kStates; ++s) {
            if (cmap[static_cast<size_t>(s)] == static_cast<uint32_t>(s)) {
                const long q = std::lround(static_cast<double>(src_w[s]) * 8.0);
                dst_w[s] = static_cast<int8_t>(std::clamp<long>(q, -127L, 127L));
            }
        }
    }
    mo.symmetrize();
    mo.loaded = true;

    double q_mae = 0.0, q_rmse = 0.0, qg_rms = 0.0;
    if (!val_samples.empty()) {
        double abs_s = 0.0, sq_s = 0.0, qdiff_sq = 0.0;
        for (const auto& s : val_samples) {
            const int par   = s.empties & 1;
            const int stage = (num_stages == 2) ? par : 0;
            const float* wf = w_fp.data() + static_cast<size_t>(stage) * static_cast<size_t>(kStates);
            const int8_t* wq = mo.weights_v3.data() + static_cast<size_t>(stage) * static_cast<size_t>(kStates);
            float pred_fp = pb[par].b;
            int32_t sum_q = mo.bias_v3[par];
            for (int p = 0; p < kPats; ++p) {
                const uint32_t idx = po[static_cast<size_t>(p)] + s.local_c[p];
                pred_fp += wf[idx];
                sum_q   += static_cast<int32_t>(wq[idx]);
            }
            const double pred_q = static_cast<double>(std::clamp<int32_t>(sum_q * 16, -p2c::SCORE_MAX, p2c::SCORE_MAX))
                                / static_cast<double>(p2c::SCORE_UNIT);
            const double y = static_cast<double>(s.y_q2) * 0.5;
            const double err = pred_q - y;
            const double qd  = pred_q - static_cast<double>(pred_fp);
            abs_s    += std::abs(err);
            sq_s     += err * err;
            qdiff_sq += qd * qd;
        }
        const double inv = 1.0 / static_cast<double>(val_samples.size());
        q_mae  = abs_s * inv;
        q_rmse = std::sqrt(sq_s * inv);
        qg_rms = std::sqrt(qdiff_sq * inv);
    }

    if (!safe_create_parent_dir(out_path)) return 1;
    if (!mo.save(out_path)) {
        std::fprintf(stderr, "Error: failed to save EGMO3 to '%s'\n", out_path.c_str());
        return 1;
    }

    const double train_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_train0).count();
    std::printf("Saved EGMO3 (%d-stage, %.2f KiB) to '%s' | quant_val_MAE=%.3f quant_val_RMSE=%.3f QuantGate_RMS=%.4f discs (%.2fs)\n",
                num_stages, static_cast<double>(mo.weights_v3.byte_size()) / 1024.0,
                out_path.c_str(), q_mae, q_rmse, qg_rms, train_sec);
    return 0;
}


inline int cmd_train_mid_mo(const ArgParser& ap) {
    const std::string ring_v2_p       = ap.get_str("--ring-v2", "");
    const std::string ring_v2_extra_p = ap.get_str("--ring-v2-extra", "");
    const std::string ring_v2_dag_p   = ap.get_str("--ring-v2-dag", "");
    const uint64_t    ring_cap        = ap.get_u64("--ring-cap", 50000000ULL);
    const std::string out_path        = ap.get_str("--out", "mid_mo_v1.midmo");
    const uint64_t    max_per_stage   = std::max<uint64_t>(64ULL, ap.get_u64("--max-per-stage", 1000000ULL));
    const int         epochs          = std::clamp(ap.get_int("--epochs", 25), 1, 500);
    const double      base_lr         = std::clamp(ap.get_double("--lr", 0.08), 1e-4, 2.0);
    const double      huber_delta     = std::clamp(ap.get_double("--huber-delta", 4.0), 0.5, 32.0);
    const int         nthreads        = std::max(1, ap.get_int("--threads", 4));

    if (ring_v2_p.empty()) {
        std::fprintf(stderr, "Error: train-mid-mo requires --ring-v2 <path>\n");
        return 1;
    }
    if (!safe_create_parent_dir(out_path)) return 1;

    const uint64_t v2_cap = ap.has_flag("--ring-cap") ? ring_cap : 0ULL;
    struct RingSource {
        std::string path;
        bool        is_dag;
    };
    std::vector<RingSource> ring_sources;
    if (!ring_v2_dag_p.empty()) {
        ring_sources.push_back(RingSource{ring_v2_dag_p, true});
    }
    ring_sources.push_back(RingSource{ring_v2_p, false});
    if (!ring_v2_extra_p.empty()) {
        ring_sources.push_back(RingSource{ring_v2_extra_p, false});
    }

    constexpr int kStages = p2c::eval::MidMoEval::kNumStages;
    constexpr int kStates = p2c::eval::MidMoEval::kNumStates;
    constexpr int kPats   = p2c::eval::MidMoEval::kNumPatterns;
    constexpr size_t kMaxValPerStage = 50000u;

    const auto& tbl  = p2c::eval::EndgameMoEval::tables_v3();
    const auto& cmap = tbl.canon_map;
    const auto& po   = tbl.pat_offset;

    struct alignas(32) CompactSampleMid {
        uint16_t local_c[kPats];
        int8_t   y_q2;
        uint8_t  ply;
        uint8_t  weight_q6;
        uint8_t  pad;
    };
    static_assert(sizeof(CompactSampleMid) == 32, "CompactSampleMid must be 32 bytes");

    std::array<std::vector<CompactSampleMid>, kStages> train_samples;
    std::array<std::vector<CompactSampleMid>, kStages> val_samples;
    for (int st = 0; st < kStages; ++st) {
        train_samples[static_cast<size_t>(st)].reserve(
            static_cast<size_t>(std::min<uint64_t>(max_per_stage, 1000000ULL)));
        val_samples[static_cast<size_t>(st)].reserve(kMaxValPerStage);
    }

    std::unordered_set<uint64_t> seen_keys;
    seen_keys.reserve(static_cast<size_t>(
        std::min<uint64_t>(static_cast<uint64_t>(kStages) * (max_per_stage + kMaxValPerStage), 6300000ULL)));

    auto all_stages_full = [&]() -> bool {
        for (int st = 0; st < kStages; ++st) {
            if (train_samples[static_cast<size_t>(st)].size() < max_per_stage ||
                val_samples[static_cast<size_t>(st)].size() < kMaxValPerStage) {
                return false;
            }
        }
        return true;
    };

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t scanned_total = 0;
    uint64_t outliers_skipped = 0;

    for (size_t ri = 0; ri < ring_sources.size(); ++ri) {
        const auto& rsrc = ring_sources[ri];
        if (all_stages_full()) break;

        const uint64_t rcap = (!rsrc.is_dag && rsrc.path == ring_v2_p) ? v2_cap : 0ULL;
        p2c::train::MmapRingBufferV2 ring;
        if (!ring.open(rsrc.path, rcap, false, true) || ring.size() == 0) {
            std::fprintf(stderr, "Error: v2 ring buffer '%s' missing or empty\n", rsrc.path.c_str());
            return 1;
        }
        const uint64_t rsz = ring.size();
        for (uint64_t k = rsz; k > 0ULL; --k) {
            if (all_stages_full()) break;
            ++scanned_total;
            const auto& s = ring.at_logical(k - 1ULL);
            if (s.weight_q8 == 0u || (s.flags & p2c::S32_IS_LEAF_RESEARCH) != 0u) continue;
            const int ts_bk = p2c::train::sample_ts_bound_kind(s);
            if (ts_bk == 1 || ts_bk == -1) continue;
            const int emp = 64 - p2c::bb::popcount(s.P | s.O);
            const int ply = 60 - emp;
            if (ply < 0 || ply > 59) continue;

            const int st = p2c::eval::MidMoEval::stage_of_ply(ply);
            const uint64_t key = p2c::hash_board_d4_canonical(s.P, s.O);
            const bool is_val = (!rsrc.is_dag) && ((key % 20ULL) == 0ULL);
            if (is_val) {
                if (val_samples[static_cast<size_t>(st)].size() >= kMaxValPerStage) continue;
            } else {
                if (train_samples[static_cast<size_t>(st)].size() >= max_per_stage) continue;
            }

            const bool is_exact = ((s.flags & p2c::S32_ENDGAME_EXACT) != 0u) || (s.depth_eff >= 64u);
            double y = 0.0;
            if (is_exact || ply >= 40) {
                y = std::clamp(p2c::q8_to_discs(s.td_anchor_q8), -64.0, 64.0);
            } else {
                const double leaf_d = std::clamp(p2c::q8_to_discs(s.leaf_val_q8), -64.0, 64.0);
                const double td_d   = std::clamp(p2c::q8_to_discs(s.td_anchor_q8), -64.0, 64.0);
                const bool is_offpol = (s.flags & p2c::S32_OFFPOLICY_TRUNC) != 0u;
                if (!is_offpol && std::abs(leaf_d - td_d) > 14.0) {
                    ++outliers_skipped;
                    continue;
                }
                y = is_offpol ? leaf_d : (0.7 * leaf_d + 0.3 * td_d);
            }

            if (!seen_keys.insert(key).second) continue;

            uint32_t off[kPats];
            p2c::eval::EndgameMoEval::compute_offsets_v3(s.P, s.O, off);
            CompactSampleMid cs{};
            for (int p = 0; p < kPats; ++p) {
                cs.local_c[p] = static_cast<uint16_t>(cmap[off[p]] - po[static_cast<size_t>(p)]);
            }
            cs.y_q2 = static_cast<int8_t>(std::clamp<long>(std::lround(y * 2.0), -127L, 127L));
            cs.ply = static_cast<uint8_t>(ply);
            const double close_w = 1.0 / (1.0 + (y / 16.0) * (y / 16.0));
            cs.weight_q6 = static_cast<uint8_t>(std::clamp<long>(std::lround(close_w * 64.0), 1L, 255L));
            cs.pad = 0u;

            if (is_val) {
                val_samples[static_cast<size_t>(st)].push_back(cs);
            } else {
                train_samples[static_cast<size_t>(st)].push_back(cs);
            }
        }
    }

    size_t total_train = 0, total_val = 0;
    for (int st = 0; st < kStages; ++st) {
        total_train += train_samples[static_cast<size_t>(st)].size();
        total_val   += val_samples[static_cast<size_t>(st)].size();
    }
    if (total_train < 64u) {
        std::fprintf(stderr, "Error: insufficient midgame [0..59] samples (train=%zu, val=%zu)\n",
                     total_train, total_val);
        return 1;
    }

    const double extract_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("TrainMidMo (6-stage): train=%zu val=%zu (scanned=%llu, outliers=%llu, %.2fs)\n",
                total_train, total_val,
                static_cast<unsigned long long>(scanned_total),
                static_cast<unsigned long long>(outliers_skipped),
                extract_sec);

    p2c::eval::MidMoEval mo;
    mo.init();

    struct StageMetrics {
        double fp_val_mae    = 0.0;
        double quant_val_mae = 0.0;
        double q_abs_sum     = 0.0;
        double q_sq_sum      = 0.0;
        double qdiff_sq_sum  = 0.0;
        size_t val_cnt       = 0;
        float  bias0         = 0.0f;
        float  bias1         = 0.0f;
    };
    std::array<StageMetrics, kStages> stage_metrics{};

    const float lr_f    = static_cast<float>(base_lr);
    const float delta_f = static_cast<float>(huber_delta);
    constexpr float kL2 = 1e-5f;

    std::atomic<int> next_stage{0};
    const int worker_cnt = std::min(nthreads, kStages);
    const auto t_train0 = std::chrono::steady_clock::now();

    auto train_worker = [&]() {
        std::vector<float> w_fp(static_cast<size_t>(kStates), 0.0f);
        std::vector<float> g2_fp(static_cast<size_t>(kStates), 0.0f);
        std::vector<uint32_t> order;

        while (true) {
            const int st = next_stage.fetch_add(1, std::memory_order_relaxed);
            if (st >= kStages) break;

            const auto& tr = train_samples[static_cast<size_t>(st)];
            const auto& va = val_samples[static_cast<size_t>(st)];
            std::fill(w_fp.begin(), w_fp.end(), 0.0f);
            std::fill(g2_fp.begin(), g2_fp.end(), 0.0f);

            struct ParityBias {
                float b  = 0.0f;
                float g2 = 0.0f;
            };
            ParityBias pb[2]{};

            if (!tr.empty()) {
                order.resize(tr.size());
                for (size_t i = 0; i < tr.size(); ++i) order[i] = static_cast<uint32_t>(i);

                for (int ep = 1; ep <= epochs; ++ep) {
                    const uint64_t seed = 0xA1D30000ULL
                        + static_cast<uint64_t>(st) * 0x10000ULL
                        + static_cast<uint64_t>(ep) * 0x9E3779B97F4A7C15ULL;
                    std::mt19937_64 rng(seed);
                    std::shuffle(order.begin(), order.end(), rng);

                    for (uint32_t sidx : order) {
                        const auto& s = tr[sidx];
                        const int par = s.ply & 1;
                        float pred = pb[par].b;
                        for (int p = 0; p < kPats; ++p) {
                            pred += w_fp[po[static_cast<size_t>(p)] + s.local_c[p]];
                        }
                        const float y     = static_cast<float>(s.y_q2) * 0.5f;
                        const float w_s   = static_cast<float>(s.weight_q6) * (1.0f / 64.0f);
                        const float diff  = pred - y;
                        const float adiff = std::abs(diff);
                        const float h_g   = (adiff <= delta_f) ? diff : (diff > 0.0f ? delta_f : -delta_f);
                        const float g_b   = w_s * h_g;

                        const float gb2 = pb[par].g2 + g_b * g_b;
                        pb[par].g2 = gb2;
                        pb[par].b -= lr_f * g_b / std::sqrt(gb2 + 1e-6f);

                        for (int p = 0; p < kPats; ++p) {
                            const uint32_t idx = po[static_cast<size_t>(p)] + s.local_c[p];
                            const float wi  = w_fp[idx];
                            const float gi  = g_b + kL2 * wi;
                            const float acc = g2_fp[idx] + gi * gi;
                            g2_fp[idx] = acc;
                            w_fp[idx]  = wi - lr_f * gi / std::sqrt(acc + 1e-6f);
                        }
                    }
                }
            }

            mo.bias[st][0] = static_cast<int32_t>(std::lround(static_cast<double>(pb[0].b) * 8.0));
            mo.bias[st][1] = static_cast<int32_t>(std::lround(static_cast<double>(pb[1].b) * 8.0));
            int8_t* dst_w = mo.weights.data() + static_cast<size_t>(st) * static_cast<size_t>(kStates);
            for (int s = 0; s < kStates; ++s) {
                if (cmap[static_cast<size_t>(s)] == static_cast<uint32_t>(s)) {
                    const long q = std::lround(static_cast<double>(w_fp[static_cast<size_t>(s)]) * 8.0);
                    dst_w[s] = static_cast<int8_t>(std::clamp<long>(q, -127L, 127L));
                }
            }

            StageMetrics m{};
            m.val_cnt = va.size();
            m.bias0   = pb[0].b;
            m.bias1   = pb[1].b;
            if (!va.empty()) {
                double fp_abs = 0.0;
                for (const auto& s : va) {
                    const int par = s.ply & 1;
                    float pred_fp = pb[par].b;
                    int32_t sum_q = mo.bias[st][par];
                    for (int p = 0; p < kPats; ++p) {
                        const uint32_t idx = po[static_cast<size_t>(p)] + s.local_c[p];
                        pred_fp += w_fp[idx];
                        sum_q   += static_cast<int32_t>(dst_w[idx]);
                    }
                    const double pred_q = static_cast<double>(
                        std::clamp<int32_t>(sum_q * 16, -p2c::SCORE_MAX, p2c::SCORE_MAX))
                        / static_cast<double>(p2c::SCORE_UNIT);
                    const double y = static_cast<double>(s.y_q2) * 0.5;
                    const double err_fp = static_cast<double>(pred_fp) - y;
                    const double err_q  = pred_q - y;
                    const double qd     = pred_q - static_cast<double>(pred_fp);
                    fp_abs         += std::abs(err_fp);
                    m.q_abs_sum    += std::abs(err_q);
                    m.q_sq_sum     += err_q * err_q;
                    m.qdiff_sq_sum += qd * qd;
                }
                const double inv = 1.0 / static_cast<double>(va.size());
                m.fp_val_mae    = fp_abs * inv;
                m.quant_val_mae = m.q_abs_sum * inv;
            }
            stage_metrics[static_cast<size_t>(st)] = m;
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(std::max(0, worker_cnt - 1)));
    for (int t = 1; t < worker_cnt; ++t) {
        workers.emplace_back(train_worker);
    }
    train_worker();
    for (auto& th : workers) th.join();

    mo.symmetrize();
    mo.loaded = true;

    if (!safe_create_parent_dir(out_path)) return 1;
    if (!mo.save(out_path)) {
        std::fprintf(stderr, "Error: failed to save MidMoEval to '%s'\n", out_path.c_str());
        return 1;
    }

    double tot_q_abs = 0.0, tot_q_sq = 0.0, tot_qd_sq = 0.0;
    size_t tot_vc = 0;
    for (int st = 0; st < kStages; ++st) {
        const auto& m = stage_metrics[static_cast<size_t>(st)];
        std::printf("  stage %d (ply %2d..%2d): train=%7zu val=%5zu | val_MAE=%.3f quant_MAE=%.3f bias=[%.3f, %.3f]\n",
                    st, st * 10, st * 10 + 9,
                    train_samples[static_cast<size_t>(st)].size(), m.val_cnt,
                    m.fp_val_mae, m.quant_val_mae, m.bias0, m.bias1);
        tot_q_abs += m.q_abs_sum;
        tot_q_sq  += m.q_sq_sum;
        tot_qd_sq += m.qdiff_sq_sum;
        tot_vc    += m.val_cnt;
    }
    const double q_mae  = (tot_vc > 0) ? (tot_q_abs / static_cast<double>(tot_vc)) : 0.0;
    const double q_rmse = (tot_vc > 0) ? std::sqrt(tot_q_sq / static_cast<double>(tot_vc)) : 0.0;
    const double qg_rms = (tot_vc > 0) ? std::sqrt(tot_qd_sq / static_cast<double>(tot_vc)) : 0.0;
    const double train_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_train0).count();
    std::printf("Saved MIDMO3 (6-stage, %.2f KiB) to '%s' | quant_val_MAE=%.3f quant_val_RMSE=%.3f QuantGate_RMS=%.4f discs (%.2fs)\n",
                static_cast<double>(mo.weights.byte_size()) / 1024.0,
                out_path.c_str(), q_mae, q_rmse, qg_rms, train_sec);
    return 0;
}

inline int cmd_train_eg_mo(const ArgParser& ap) {
    return cmd_train_eg_mo_v3(ap);
}

