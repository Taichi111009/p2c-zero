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

inline int cmd_train_p2core(const ArgParser& ap) {
    const std::string ring_v2_p        = ap.get_str("--ring-v2", "");
    const std::string ring_v2_extra_p  = ap.get_str("--ring-v2-extra", "");
    const std::string ring_v2_extra2_p = ap.get_str("--ring-v2-extra2", "");
    const std::string ring_v2_extra3_p = ap.get_str("--ring-v2-extra3", "");
    const std::string ring_v2_extra4_p = ap.get_str("--ring-v2-extra4", "");
    const std::string ring_v2_dag_p    = ap.get_str("--ring-v2-dag", "");
    const std::string arch            = ap.get_str("--arch", "v1");
    const std::string out_p2z         = ap.get_str("--out", "p2core_v1.p2z");
    const uint64_t    ring_cap        = ap.get_u64("--ring-cap", 0ULL);
    if (ring_v2_p.empty()) {
        std::fprintf(stderr, "Error: train-p2core requires --ring-v2 <path>\n");
        return 1;
    }
    if (arch != "v1" && arch != "v2" && arch != "v3" && arch != "v4") {
        std::fprintf(stderr, "Error: train-p2core --arch must be 'v1', 'v2', 'v3', or 'v4' (got '%s')\n", arch.c_str());
        return 1;
    }
    p2c::train::MmapRingBufferV2 ring_v2;
    if (!ring_v2.open(ring_v2_p, ring_cap, false, true) || ring_v2.size() == 0) {
        std::fprintf(stderr, "Error: failed to open v2 ring buffer '%s'\n", ring_v2_p.c_str());
        return 1;
    }
    p2c::train::MmapRingBufferV2 ring_v2_extra;
    const p2c::train::MmapRingBufferV2* extra_ptr = nullptr;
    if (!ring_v2_extra_p.empty()) {
        if (!ring_v2_extra.open(ring_v2_extra_p, 0ULL, false, true) || ring_v2_extra.size() == 0) {
            std::fprintf(stderr, "Error: failed to open extra v2 ring buffer '%s'\n", ring_v2_extra_p.c_str());
            return 1;
        }
        extra_ptr = &ring_v2_extra;
    }
    p2c::train::MmapRingBufferV2 ring_v2_extra2;
    const p2c::train::MmapRingBufferV2* extra2_ptr = nullptr;
    if (!ring_v2_extra2_p.empty()) {
        if (!ring_v2_extra2.open(ring_v2_extra2_p, 0ULL, false, true) || ring_v2_extra2.size() == 0) {
            std::fprintf(stderr, "Error: failed to open extra2 v2 ring buffer '%s'\n", ring_v2_extra2_p.c_str());
            return 1;
        }
        extra2_ptr = &ring_v2_extra2;
    }
    p2c::train::MmapRingBufferV2 ring_v2_extra3;
    const p2c::train::MmapRingBufferV2* extra3_ptr = nullptr;
    if (!ring_v2_extra3_p.empty()) {
        if (!ring_v2_extra3.open(ring_v2_extra3_p, 0ULL, false, true) || ring_v2_extra3.size() == 0) {
            std::fprintf(stderr, "Error: failed to open extra3 v2 ring buffer '%s'\n", ring_v2_extra3_p.c_str());
            return 1;
        }
        extra3_ptr = &ring_v2_extra3;
    }
    p2c::train::MmapRingBufferV2 ring_v2_extra4;
    const p2c::train::MmapRingBufferV2* extra4_ptr = nullptr;
    if (!ring_v2_extra4_p.empty()) {
        if (!ring_v2_extra4.open(ring_v2_extra4_p, 0ULL, false, true) || ring_v2_extra4.size() == 0) {
            std::fprintf(stderr, "Error: failed to open extra4 v2 ring buffer '%s'\n", ring_v2_extra4_p.c_str());
            return 1;
        }
        extra4_ptr = &ring_v2_extra4;
    }
    p2c::train::MmapRingBufferV2 ring_v2_dag;
    const p2c::train::MmapRingBufferV2* dag_ptr = nullptr;
    if (!ring_v2_dag_p.empty()) {
        if (!ring_v2_dag.open(ring_v2_dag_p, 0ULL, false, true) || ring_v2_dag.size() == 0) {
            std::fprintf(stderr, "Error: failed to open dag v2 ring buffer '%s'\n", ring_v2_dag_p.c_str());
            return 1;
        }
        dag_ptr = &ring_v2_dag;
    }
    if (!safe_create_parent_dir(out_p2z)) return 1;

    p2c::train::P2CoreTrainConfig cfg{};
    cfg.num_threads   = ap.get_int("--threads", 4);
    cfg.batch_size    = ap.get_int("--batch", 4096);
    cfg.num_stages    = ap.get_int("--num-stages", 22);
    if (cfg.num_stages != 22 && cfg.num_stages != 60) {
        std::fprintf(stderr, "Error: train-p2core --num-stages must be 22 or 60 (got %d)\n", cfg.num_stages);
        return 1;
    }
    cfg.phase1_epochs = ap.get_int("--phase1-epochs", 6);
    cfg.phase2_epochs = ap.get_int("--phase2-epochs", 4);
    cfg.sigma_epochs  = ap.get_int("--sigma-epochs", 6);
    cfg.p1_lr_start   = static_cast<float>(ap.get_double("--p1-lr", 0.025));
    cfg.p1_lr_end     = static_cast<float>(ap.get_double("--p1-lr-end", 0.001));
    cfg.p2_lr_start   = static_cast<float>(ap.get_double("--p2-lr", 0.010));
    cfg.p2_lr_end     = static_cast<float>(ap.get_double("--p2-lr-end", 0.001));
    cfg.sigma_lr      = static_cast<float>(ap.get_double("--sigma-lr", 0.025));
    cfg.l2_reg        = static_cast<float>(ap.get_double("--l2-reg", 2.5e-4));
    cfg.parent_l2_reg = static_cast<float>(ap.get_double("--parent-l2-reg", 1.0e-4));
    cfg.wd_mid22      = static_cast<float>(ap.get_double("--wd-mid22", 1.5e-4));
    cfg.wd_fine60     = static_cast<float>(ap.get_double("--wd-fine60", 4.0e-4));
    cfg.pair_weight   = static_cast<float>(ap.get_double("--pair-weight", 0.25));
    cfg.gen_half_life = static_cast<float>(ap.get_double("--gen-half-life", 0.0));
    cfg.gen_min_weight = static_cast<float>(ap.get_double("--gen-min-weight", 0.20));
    cfg.use_wdl_loss   = !ap.has_flag("--no-wdl-loss");
    cfg.recent_ratio   = static_cast<float>(ap.get_double("--recent-ratio", 0.0));
    cfg.recent_window  = ap.get_u64("--recent-window", 0ULL);
    cfg.train_nl_head  = !ap.has_flag("--no-nl-head");
    cfg.train_sigma   = !ap.has_flag("--no-sigma");
    cfg.apply_unit_slope     = ap.has_flag("--unit-slope");
    const std::string opt_str = ap.get_str("--optimizer", "adamw");
    if (opt_str != "adamw" && opt_str != "pcg") {
        std::fprintf(stderr, "Error: train-p2core --optimizer must be 'adamw' or 'pcg' (got '%s')\n", opt_str.c_str());
        return 1;
    }
    cfg.use_pcg              = (opt_str == "pcg");
    cfg.pcg_outer            = ap.get_int("--pcg-outer", 6);
    cfg.pcg_inner            = ap.get_int("--pcg-inner", 12);
    cfg.tail_window          = ap.get_u64("--tail-window", 0ULL);
    cfg.old_weight           = static_cast<float>(ap.get_double("--old-weight", 0.25));
    cfg.d4_leaf_weight       = static_cast<float>(ap.get_double("--d4-leaf-weight", 0.15));
    cfg.skip_d4_leaves       = ap.has_flag("--skip-d4-leaves");
    cfg.pcg_close_weight     = ap.has_flag("--pcg-close-weight");
    cfg.pcg_wdl_alpha        = static_cast<float>(ap.get_double("--pcg-wdl-alpha", 0.15));
    cfg.pcg_lam0             = static_cast<float>(ap.get_double("--pcg-lam0", 3.0));
    cfg.pcg_lameven          = static_cast<float>(ap.get_double("--pcg-lameven", 16.0));
    cfg.pcg_lamodd           = static_cast<float>(ap.get_double("--pcg-lamodd", 2.0));
    cfg.pcg_hier             = !ap.has_flag("--no-pcg-hier");
    cfg.pcg_multiscale       = !ap.has_flag("--no-pcg-multiscale");
    cfg.pcg_child_thomas     = !ap.has_flag("--no-pcg-child-thomas");
    const bool ms            = cfg.pcg_multiscale;
    cfg.pcg_lam0_glob_p      = static_cast<float>(ap.get_double("--pcg-lam0-glob-p", 0.5));
    cfg.pcg_lam0_glob_c      = static_cast<float>(ap.get_double("--pcg-lam0-glob-c", 3.0));
    cfg.pcg_lam0_c6_p        = static_cast<float>(ap.get_double("--pcg-lam0-c6-p", 2.0));
    cfg.pcg_lam0_c6_c        = static_cast<float>(ap.get_double("--pcg-lam0-c6-c", 10.0));
    cfg.pcg_lam_c6_adj       = static_cast<float>(ap.get_double("--pcg-lam-c6-adj", 12.0));
    cfg.pcg_lam0_parent      = static_cast<float>(ap.get_double("--pcg-lam0-parent", ms ? 6.0 : 1.0));
    cfg.pcg_lameven_parent   = static_cast<float>(ap.get_double("--pcg-lameven-parent", 30.0));
    cfg.pcg_lam0_child       = static_cast<float>(ap.get_double("--pcg-lam0-child", ms ? 24.0 : 6.0));
    cfg.pcg_lameven_child    = static_cast<float>(ap.get_double("--pcg-lameven-child", 24.0));
    cfg.pcg_lam0_small       = static_cast<float>(ap.get_double("--pcg-lam0-small", ms ? 8.0 : 2.0));
    cfg.pcg_lam0_surplus     = static_cast<float>(ap.get_double("--pcg-lam0-surplus", 0.75));
    cfg.pcg_pair_bounded     = !ap.has_flag("--pcg-pair-legacy");
    cfg.pcg_pair_weight      = static_cast<float>(ap.get_double("--pcg-pair-weight", 0.25));
    cfg.pcg_pair_delta       = static_cast<float>(ap.get_double("--pcg-pair-delta", 2.0));
    cfg.pcg_pair_over_eps    = static_cast<float>(ap.get_double("--pcg-pair-over-eps", 0.10));
    cfg.pcg_pair_tau         = static_cast<float>(ap.get_double("--pcg-pair-tau", 3.0));
    cfg.continuous_w_fin     = !ap.has_flag("--legacy-w-fin");
    cfg.extra_tail_window    = ap.get_u64("--extra-tail-window", 0ULL);
    cfg.extra_weight         = static_cast<float>(ap.get_double("--extra-weight", 1.0));
    cfg.extra_skip_d4_leaves = ap.has_flag("--extra-skip-d4-leaves");
    cfg.extra2_tail_window   = ap.get_u64("--extra2-tail-window", 0ULL);
    cfg.extra2_weight        = static_cast<float>(ap.get_double("--extra2-weight", 1.0));
    cfg.extra2_skip_d4_leaves = ap.has_flag("--extra2-skip-d4-leaves");
    cfg.extra3_tail_window    = ap.get_u64("--extra3-tail-window", 0ULL);
    cfg.extra3_weight         = static_cast<float>(ap.get_double("--extra3-weight", 1.0));
    cfg.extra3_skip_d4_leaves = ap.has_flag("--extra3-skip-d4-leaves");
    cfg.extra4_tail_window    = ap.get_u64("--extra4-tail-window", 0ULL);
    cfg.extra4_weight         = static_cast<float>(std::clamp(ap.get_double("--extra4-weight", 1.0), 0.0, 10.0));
    cfg.extra4_skip_d4_leaves = ap.has_flag("--extra4-skip-d4-leaves");
    cfg.extra4_skip_distill   = ap.has_flag("--extra4-no-distill");
    cfg.no_d4_leaf_boost     = ap.has_flag("--no-d4-leaf-boost");
    cfg.dag_weight           = static_cast<float>(ap.get_double("--dag-weight", 1.0));
    cfg.dag_replace_ply      = ap.get_int("--dag-replace-ply", 9);
    cfg.mlp_kappa            = static_cast<float>(ap.get_double("--mlp-kappa", -1.0));
    cfg.mlp_map_inner        = ap.get_int("--mlp-map-inner", 10);
    cfg.enable_qat           = !ap.has_flag("--no-qat");
    cfg.qat_epochs           = ap.get_int("--qat-epochs", 2);
    cfg.qat_lr_start         = static_cast<float>(ap.get_double("--qat-lr", 0.004));
    cfg.qat_lr_end           = static_cast<float>(ap.get_double("--qat-lr-end", 0.0004));
    cfg.qat_pair_weight      = static_cast<float>(ap.get_double("--qat-pair-weight", 0.40));
    cfg.qat_anchor_reg       = static_cast<float>(ap.get_double("--qat-anchor-reg", 5.0e-4));
    cfg.qat_sat_penalty      = static_cast<float>(ap.get_double("--qat-sat-penalty", 0.05));
    cfg.qat_stage_shifts     = !ap.has_flag("--no-qat-stage-shifts");
    cfg.use_rcr_pair         = ap.has_flag("--rcr-pair");
    cfg.eg_weight_scale      = static_cast<float>(std::clamp(ap.get_double("--eg-weight-scale", 1.0), 0.0, 2.0));
    cfg.treestrap_weight     = static_cast<float>(std::clamp(ap.get_double("--treestrap-weight", 0.50), 0.0, 2.0));
    cfg.train_folded_fm      = ap.has_flag("--folded-fm");
    cfg.fm_rank              = ap.get_int("--fm-rank", 16);
    if (cfg.fm_rank != 8 && cfg.fm_rank != 16) {
        std::fprintf(stderr, "Error: --fm-rank must be 8 or 16 (got %d)\n", cfg.fm_rank);
        return 1;
    }
    cfg.fm_epochs            = ap.get_int("--fm-epochs", 3);
    cfg.fm_lr_start          = static_cast<float>(ap.get_double("--fm-lr", 0.015));
    cfg.fm_lr_end            = static_cast<float>(ap.get_double("--fm-lr-end", 0.001));
    cfg.fm_l2_reg            = static_cast<float>(ap.get_double("--fm-l2", 5.0e-4));
    cfg.fm_hl_weight         = static_cast<float>(ap.get_double("--fm-hl-weight", 0.15));
    cfg.fm_joint_epochs       = std::max(0, ap.get_int("--fm-joint-epochs", 0));
    cfg.fm_joint_lr_start     = static_cast<float>(ap.get_double("--fm-joint-lr", 0.002));
    cfg.fm_joint_lr_end       = static_cast<float>(ap.get_double("--fm-joint-lr-end", 0.0003));
    cfg.fm_joint_lin_lr_ratio = static_cast<float>(std::clamp(ap.get_double("--fm-joint-lin-ratio", 0.20), 0.01, 1.0));
    cfg.fm_joint_anchor_reg   = static_cast<float>(std::clamp(ap.get_double("--fm-joint-anchor", 5.0e-4), 0.0, 0.1));
    cfg.fm_v2_head            = ap.has_flag("--fm-v2-head");
    cfg.fm_joint_pair_weight  = static_cast<float>(std::clamp(ap.get_double("--fm-joint-pair-weight", 0.30), 0.0, 4.0));
    cfg.fm_own_weight         = static_cast<float>(std::clamp(ap.get_double("--fm-own-weight", 0.0), 0.0, 2.0));
    cfg.train_dual_screlu     = ap.has_flag("--dual-screlu");
    cfg.ds_exact_mob          = !ap.has_flag("--no-exact-mob");
    cfg.ds_rank               = ap.get_int("--ds-rank", 16);
    if (cfg.ds_rank != 16 && cfg.ds_rank != 32) {
        std::fprintf(stderr, "Error: --ds-rank must be 16 or 32 (got %d)\n", cfg.ds_rank);
        return 1;
    }
    cfg.ds_l2                 = ap.has_flag("--ds-l2");
    cfg.ds_pat8               = ap.has_flag("--ds-pat8");
    if ((cfg.ds_l2 || cfg.ds_pat8) && (!cfg.train_dual_screlu || cfg.ds_rank != 32)) {
        std::fprintf(stderr, "Error: --ds-l2 and --ds-pat8 require --dual-screlu --ds-rank 32\n");
        return 1;
    }
    if (cfg.ds_pat8 && arch != "v3") {
        std::fprintf(stderr, "Error: --ds-pat8 requires --arch v3\n");
        return 1;
    }
    if (cfg.train_folded_fm && cfg.train_dual_screlu) {
        std::fprintf(stderr, "Error: --folded-fm and --dual-screlu are mutually exclusive\n");
        return 1;
    }
    {
        const std::string dt_raw = ap.get_str("--distill-teachers", "");
        if (!dt_raw.empty()) {
            size_t pos = 0;
            while (pos <= dt_raw.size() && cfg.distill_teachers.size() < 8u) {
                const size_t comma = dt_raw.find(',', pos);
                const size_t end = (comma == std::string::npos) ? dt_raw.size() : comma;
                size_t b = pos;
                while (b < end && (dt_raw[b] == ' ' || dt_raw[b] == '\t' || dt_raw[b] == '\r' || dt_raw[b] == '\n')) ++b;
                size_t e = end;
                while (e > b && (dt_raw[e - 1] == ' ' || dt_raw[e - 1] == '\t' || dt_raw[e - 1] == '\r' || dt_raw[e - 1] == '\n')) --e;
                if (e > b) cfg.distill_teachers.emplace_back(dt_raw.substr(b, e - b));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
    }
    cfg.distill_alpha        = static_cast<float>(std::clamp(ap.get_double("--distill-alpha", 0.50), 0.0, 0.95));
    cfg.distill_tau_u        = static_cast<float>(std::clamp(ap.get_double("--distill-tau-u", 3.50), 0.0, 20.0));
    cfg.distill_max_ply      = std::clamp(ap.get_int("--distill-max-ply", 42), 0, 60);
    cfg.distill_hl_alpha     = static_cast<float>(std::clamp(ap.get_double("--distill-hl-alpha", 0.50), 0.0, 1.0));
    cfg.adamw_close_weight   = ap.has_flag("--adamw-close-weight");
    cfg.qat_dampen           = static_cast<float>(std::clamp(ap.get_double("--qat-dampen", 0.0), 0.0, 0.5));
    cfg.qat_ema_decay        = static_cast<float>(std::clamp(ap.get_double("--qat-ema-decay", 0.0), 0.0, 0.9999));
    cfg.close_weight_max_ply = std::clamp(ap.get_int("--close-weight-max-ply", 60), 0, 60);
    cfg.close_weight_floor   = static_cast<float>(std::clamp(ap.get_double("--close-weight-floor", 0.20), 0.05, 1.0));
    cfg.qat_jitter_weight    = static_cast<float>(std::clamp(ap.get_double("--qat-jitter-weight", 0.0), 0.0, 2.0));
    cfg.qat_jitter_stride    = std::clamp(ap.get_int("--qat-jitter-stride", 8), 1, 64);
    cfg.wdl_power_alpha      = static_cast<float>(std::clamp(ap.get_double("--wdl-power-alpha", 0.0), 0.0, 0.85));
    cfg.seed                 = ap.get_u64("--seed", 0xC0DE6401ULL);

    p2c::train::P2CorePipelineReport rep{};
    if (arch != "v3") {
        std::fprintf(stderr, "Error: only --arch v3 is supported (got '%s')\n", arch.c_str());
        return 1;
    }
    p2c::train::P2CoreV3Trainer trainer(cfg.seed);
    rep = trainer.train_from_ring_v2(ring_v2, out_p2z, cfg, extra_ptr, dag_ptr, extra2_ptr, extra3_ptr, extra4_ptr);
    const int report_stages = (cfg.num_stages == 60) ? 60 : p2c::eval::P2CoreEval::kDefaultStages;
    std::printf("TrainP2Core: Train=%llu Val=%llu | P1(MAE=%.3f mid20_30=%.3f) -> P2(MAE=%.3f mid20_30=%.3f PairAcc=%.4f nl_stages=%d/%d) | SigRMSE=%.3f | QuantRMS=%.4f (%s) QuantVal(MAE=%.3f mid20_30=%.3f PairAcc=%.4f)",
                static_cast<unsigned long long>(rep.train_count),
                static_cast<unsigned long long>(rep.val_count),
                rep.phase1_val.overall_mae_discs,
                rep.phase1_val.mid20_30_mae,
                rep.phase2_val.overall_mae_discs,
                rep.phase2_val.mid20_30_mae,
                rep.phase2_val.pair_acc,
                rep.nl_stages_enabled, report_stages,
                rep.sigma_rmse_discs,
                rep.quant_rms_discs,
                rep.quant_passed ? "PASS" : "WARN",
                rep.quant_val.overall_mae_discs,
                rep.quant_val.mid20_30_mae,
                rep.quant_val.pair_acc);
    if (arch == "v3" || arch == "v4") {
        std::printf(" Shifts(A=%.2f B=%.2f C=%.2f)", rep.avg_shift_a, rep.avg_shift_b, rep.avg_shift_c);
    }
    if (cfg.train_folded_fm) {
        std::printf(" FM(k=%d%s en=%d/%d valMAE=%.3f)",
                    cfg.fm_rank, cfg.fm_v2_head ? " v2" : "",
                    rep.fm_stages_enabled, report_stages, rep.fm_val_mae_discs);
    }
    if (cfg.train_dual_screlu) {
        std::printf(" DS(H=%d%s%s mob=%d en=%d/%d valMAE=%.3f)",
                    cfg.ds_rank,
                    cfg.ds_l2 ? "+L2" : "",
                    cfg.ds_pat8 ? "+P8" : "",
                    cfg.ds_exact_mob ? 1 : 0,
                    rep.fm_stages_enabled, report_stages, rep.fm_val_mae_discs);
    }
    if (cfg.fm_joint_epochs > 0) {
        std::printf(" Joint(ep=%d pw=%.2f valMAE=%.3f)",
                    cfg.fm_joint_epochs, static_cast<double>(cfg.fm_joint_pair_weight),
                    rep.fm_joint_val_mae_discs);
    }
    if (cfg.fm_own_weight > 0.0f && rep.own_sample_count > 0u) {
        std::printf(" Own(n=%llu w=%.2f valMAE=%.3f)",
                    static_cast<unsigned long long>(rep.own_sample_count),
                    static_cast<double>(cfg.fm_own_weight),
                    rep.fm_own_val_mae);
    }
    if (rep.eval_jitter_discs > 0.0) {
        std::printf(" Jitter(all=%.3f eg19_26=%.3f)", rep.eval_jitter_discs, rep.eval_jitter_eg19_26);
    }
    std::printf(" saved=%d (%.1fs)\n", rep.saved ? 1 : 0, rep.elapsed_sec);
    return rep.saved ? 0 : 1;
}

inline std::shared_ptr<const p2c::eval::EndgameMoEval> load_eg_mo_file(const std::string& path, bool& ok) {
    ok = true;
    if (path.empty()) return nullptr;
    auto mo = std::make_shared<p2c::eval::EndgameMoEval>();
    if (!mo->load(path)) {
        std::fprintf(stderr, "Error: failed to load EndgameMoEval '%s'\n", path.c_str());
        ok = false;
        return nullptr;
    }
    return mo;
}

inline std::shared_ptr<const p2c::eval::MidMoEval> load_mid_mo_file(const std::string& path, bool& ok) {
    ok = true;
    if (path.empty()) return nullptr;
    auto mo = std::make_shared<p2c::eval::MidMoEval>();
    if (!mo->load(path)) {
        std::fprintf(stderr, "Error: failed to load MidMoEval '%s'\n", path.c_str());
        ok = false;
        return nullptr;
    }
    return mo;
}

struct CommonSearchCliOpts {
    int   endgame_empties        = 12;
    int   endgame_wld_empties    = 0;
    int   endgame_mpc_empties    = 0;
    float endgame_mpc_t          = 1.85f;
    int   endgame_mpc_leaf_exact = 12;
    float mpc_t_base             = 1.55f;
    bool  multi_stage_mpc        = false;
    bool  static_mpc             = false;
    bool  fast_gate              = false;
    float fast_gate_mult         = 2.5f;
    bool  fast_move_order        = false;
    bool  midgame_lmr_v2         = false;
    bool  endgame_ladder         = false;
    bool  eg_wld_first           = false;
    bool  cut_asym_mpc           = false;
    float cut_mpc_t_delta        = 0.12f;
    bool  mid_iir                = false;
    int   iir_min_depth          = 6;
    bool  mid_multicut           = false;
    int   multicut_m             = 6;
    int   multicut_c             = 3;
    bool  raw_enable_lmr         = false;
    bool  raw_no_lmr             = false;
    bool  disable_lmr            = true;
    bool  mpc_no_recursive       = false;
    bool  mid_mpc_recursive      = false;
    int   d1_skip_moves_empties  = 20;
    bool  d2_tt_probe            = true;
    float static_mpc_d2_t_offset = 0.35f;
    bool  mid_mpc_d3             = true;
    int   mo_1ply_top_k          = 5;
    int   etc_min_depth          = 6;
    bool  use_corr_hist          = false;
    float corr_hist_scale        = 1.0f;
    bool  mpc_tt_store           = false;
    bool  use_ua_mpc             = false;
    float ua_mpc_strength        = 1.0f;
};

static CommonSearchCliOpts parse_common_search_cli(const ArgParser& ap,
                                                   bool spsa_defaults = false,
                                                   int default_endgame = -1) {
    CommonSearchCliOpts o{};
    const int def_eg = (default_endgame >= 0) ? default_endgame : (spsa_defaults ? 18 : 12);
    o.endgame_empties        = ap.get_int("--endgame", def_eg);
    o.endgame_wld_empties    = ap.get_int("--endgame-wld", 0);
    o.endgame_mpc_empties    = ap.get_int("--endgame-mpc", spsa_defaults ? 26 : 0);
    o.endgame_mpc_t          = static_cast<float>(ap.get_double("--endgame-mpc-t", 1.85));
    o.endgame_mpc_leaf_exact = ap.get_int("--endgame-mpc-leaf", spsa_defaults ? 14 : 12);
    o.mpc_t_base             = static_cast<float>(ap.get_double("--mpc-t-base", spsa_defaults ? 0.95 : 1.55));
    o.multi_stage_mpc        = spsa_defaults ? !ap.has_flag("--no-multi-mpc") : ap.has_flag("--multi-mpc");
    o.static_mpc             = spsa_defaults ? !ap.has_flag("--no-static-mpc") : ap.has_flag("--static-mpc");
    o.fast_gate              = ap.has_flag("--fast-gate");
    o.fast_gate_mult         = static_cast<float>(ap.get_double("--fast-gate-mult", 2.5));
    o.fast_move_order        = ap.has_flag("--fast-mo");
    o.midgame_lmr_v2         = ap.has_flag("--mid-lmr");
    o.endgame_ladder         = spsa_defaults ? !ap.has_flag("--no-eg-ladder") : ap.has_flag("--eg-ladder");
    o.eg_wld_first           = ap.has_flag("--eg-wld-first");
    o.cut_asym_mpc           = ap.has_flag("--cut-asym-mpc");
    o.cut_mpc_t_delta        = static_cast<float>(std::clamp(ap.get_double("--cut-mpc-delta", 0.12), 0.0, 0.50));
    o.mid_iir                = ap.has_flag("--mid-iir");
    o.iir_min_depth          = std::clamp(ap.get_int("--iir-min-depth", 6), 4, 12);
    o.mid_multicut           = ap.has_flag("--mid-multicut");
    o.multicut_m             = std::clamp(ap.get_int("--multicut-m", 6), 2, 12);
    o.multicut_c             = std::clamp(ap.get_int("--multicut-c", 3), 2, 6);
    o.raw_enable_lmr         = o.midgame_lmr_v2 || ap.has_flag("--enable-lmr");
    o.raw_no_lmr             = ap.has_flag("--no-lmr");
    o.disable_lmr            = o.raw_no_lmr ? true : !o.raw_enable_lmr;
    o.mpc_no_recursive       = ap.has_flag("--mpc-no-rec");
    o.mid_mpc_recursive      = ap.has_flag("--mid-mpc-rec");
    o.d1_skip_moves_empties  = ap.get_int("--d1-skip-moves-emp", 20);
    o.d2_tt_probe            = !ap.has_flag("--no-d2-tt-probe");
    o.static_mpc_d2_t_offset = static_cast<float>(ap.get_double("--d2-mpc-offset", 0.35));
    o.mid_mpc_d3             = !ap.has_flag("--no-mid-mpc-d3");
    o.mo_1ply_top_k          = ap.get_int("--mo-1ply-top-k", 5);
    o.etc_min_depth          = ap.get_int("--etc-min-depth", 6);
    o.use_corr_hist          = ap.has_flag("--corr-hist");
    o.corr_hist_scale        = static_cast<float>(ap.get_double("--corr-hist-scale", 1.0));
    o.mpc_tt_store           = ap.has_flag("--mpc-tt-store");
    o.use_ua_mpc             = ap.has_flag("--ua-mpc");
    o.ua_mpc_strength        = std::clamp(static_cast<float>(ap.get_double("--ua-mpc-strength", 1.0)), 0.0f, 2.0f);
    return o;
}

inline int cmd_arena(const ArgParser& ap) {
    ModelKind mk_cand = ModelKind::P2CoreV3;
    ModelKind mk_base = ModelKind::Null;
    if (!parse_model_kind(ap.get_str("--cand-model", "cand_b8"), mk_cand)) return 1;
    if (!parse_model_kind(ap.get_str("--base-model", "null"), mk_base)) return 1;

    const std::string cand_w     = ap.get_str("--cand-weights", "");
    const std::string base_w     = ap.get_str("--base-weights", "");
    const std::string xot_p      = ap.get_str("--xot", "data/xot_openings.txt");
    const std::string mpc_shared = ap.get_str("--mpc-csv", "");
    const std::string cand_mpc_p = ap.get_str("--cand-mpc-csv", mpc_shared);
    const std::string base_mpc_p = ap.get_str("--base-mpc-csv", mpc_shared);
    const std::string pwl_shared = ap.get_str("--pwl-csv", "");
    const std::string cand_pwl_p = ap.get_str("--cand-pwl-csv", pwl_shared);
    const std::string base_pwl_p = ap.get_str("--base-pwl-csv", pwl_shared);
    const std::string fg_shared  = ap.get_str("--fg-csv", "");
    const std::string cand_fg_p  = ap.get_str("--cand-fg-csv", fg_shared);
    const std::string base_fg_p  = ap.get_str("--base-fg-csv", fg_shared);
    const std::string mo_shared      = ap.get_str("--eg-mo", "");
    const std::string cand_mo_p      = ap.get_str("--cand-eg-mo", mo_shared);
    const std::string base_mo_p      = ap.get_str("--base-eg-mo", mo_shared);
    const std::string mid_mo_shared  = ap.get_str("--mid-mo", "");
    const std::string cand_mid_mo_p  = ap.get_str("--cand-mid-mo", mid_mo_shared);
    const std::string base_mid_mo_p  = ap.get_str("--base-mid-mo", mid_mo_shared);

    bool mo_ok1 = true, mo_ok2 = true, mid_ok1 = true, mid_ok2 = true;
    auto cand_mo     = load_eg_mo_file(cand_mo_p, mo_ok1);
    auto base_mo     = load_eg_mo_file(base_mo_p, mo_ok2);
    auto cand_mid_mo = load_mid_mo_file(cand_mid_mo_p, mid_ok1);
    auto base_mid_mo = load_mid_mo_file(base_mid_mo_p, mid_ok2);
    if (!mo_ok1 || !mo_ok2 || !mid_ok1 || !mid_ok2) return 1;

    auto openings = p2c::arena::load_xot_openings(xot_p);
    if (openings.empty()) {
        openings = p2c::arena::generate_xot_openings(300);
    }

    p2c::search::MpcTable cand_mpc, base_mpc;
    const p2c::search::MpcTable* cand_mpc_ptr = nullptr;
    const p2c::search::MpcTable* base_mpc_ptr = nullptr;
    const double shared_eg_c0 = ap.get_double("--eg-mpc-c0", 0.0);
    const double cand_eg_c0   = ap.get_double("--cand-eg-mpc-c0", shared_eg_c0);
    const double base_eg_c0   = ap.get_double("--base-eg-mpc-c0", shared_eg_c0);
    if (!cand_mpc_p.empty()) {
        if (!p2c::train::load_calibrated_mpc(cand_mpc_p, cand_mpc)) {
            std::fprintf(stderr, "Error: failed to load candidate MPC CSV '%s'\n", cand_mpc_p.c_str());
            return 1;
        }
        if (cand_eg_c0 > 0.0) {
            cand_mpc.override_param_eg_c0(static_cast<float>(cand_eg_c0), 1.0f);
        }
        cand_mpc_ptr = &cand_mpc;
    }
    if (!base_mpc_p.empty()) {
        if (!p2c::train::load_calibrated_mpc(base_mpc_p, base_mpc)) {
            std::fprintf(stderr, "Error: failed to load baseline MPC CSV '%s'\n", base_mpc_p.c_str());
            return 1;
        }
        if (base_eg_c0 > 0.0) {
            base_mpc.override_param_eg_c0(static_cast<float>(base_eg_c0), 1.0f);
        }
        base_mpc_ptr = &base_mpc;
    }

    const auto scli = parse_common_search_cli(ap, false);

    p2c::arena::ArenaConfig cfg{};
    cfg.depth               = ap.get_int("--depth", 4);
    cfg.time_limit_ms       = ap.get_int("--time-ms", 0);
    cfg.game_time_ms        = ap.get_int("--game-time-ms", 0);
    cfg.endgame_empties          = scli.endgame_empties;
    cfg.endgame_mpc_empties      = scli.endgame_mpc_empties;
    cfg.cand_endgame_mpc_empties = ap.get_int("--cand-endgame-mpc", -1);
    cfg.base_endgame_mpc_empties = ap.get_int("--base-endgame-mpc", -1);
    cfg.endgame_mpc_t            = scli.endgame_mpc_t;
    cfg.endgame_mpc_leaf_exact   = scli.endgame_mpc_leaf_exact;
    cfg.cand_endgame_wld_empties = ap.get_int("--cand-endgame-wld", scli.endgame_wld_empties);
