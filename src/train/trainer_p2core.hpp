#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "eval/eval_p2core.hpp"
#include "train/ring_buffer.hpp"
#include "train/trainer_eofm.hpp"

namespace p2c::train {

struct P2CoreTrainConfig {
    int      num_threads    = 4;
    int      batch_size     = 4096;
    int      phase1_epochs  = 4;
    int      phase2_epochs  = 4;
    int      sigma_epochs   = 6;
    float    p1_lr_start    = 0.15f;
    float    p1_lr_end      = 0.02f;
    float    p2_lr_start    = 0.020f;
    float    p2_lr_end      = 0.002f;
    float    sigma_lr       = 0.025f;
    float    l2_reg         = 1.0e-5f;
    float    huber_delta    = 6.0f;
    float    recent_ratio   = 0.0f;
    uint64_t recent_window  = 0ULL;
    bool     train_nl_head  = true;
    bool     train_sigma    = true;
    uint64_t seed           = 0xC0DE6401ULL;
};

struct P2CoreValReport {
    double overall_mae_discs = 0.0;
    double overall_rmse      = 0.0;
    double mid20_30_mae      = 0.0;
    uint64_t count           = 0;
};

struct P2CorePipelineReport {
    uint64_t        train_count      = 0;
    uint64_t        val_count        = 0;
    P2CoreValReport phase1_val{};
    P2CoreValReport phase2_val{};
    int             nl_stages_enabled = 0;
    double          sigma_rmse_discs  = 0.0;
    double          quant_rms_discs   = 0.0;
    bool            quant_passed      = false;
    bool            saved             = false;
    double          elapsed_sec       = 0.0;
};

class P2CoreTrainer {
public:
    using EvalT = p2c::eval::P2CoreEval;
    static constexpr int kNumStages   = EvalT::kNumStages;
    static constexpr int kNumPatterns = EvalT::kNumPatterns;
    static constexpr int kNumGroups   = EvalT::kNumGroups;
    static constexpr int kGroupSize   = EvalT::kGroupSize;
    static constexpr int kNlHidden    = EvalT::kNlHidden;
    static constexpr int kTotalStates = EvalT::kTotalStates;
    static constexpr int kVarStates   = EvalT::kVarStates;
    static constexpr int kVarInsts    = EvalT::kVarInsts;

    explicit P2CoreTrainer(uint64_t seed = 0xC0DE6401ULL) : rng_(seed) {}

    P2CorePipelineReport train_from_ring_v2(const MmapRingBufferV2& ring,
                                            const std::string& out_path,
                                            const P2CoreTrainConfig& cfg) {
        const auto t0 = std::chrono::steady_clock::now();
        P2CorePipelineReport rep{};

        const uint64_t total_n = ring.size();
        if (total_n < 16ULL) return rep;

        // Deterministic 95/5 split respecting Sample32 pair boundaries (even/odd slots)
        std::vector<uint64_t> train_idx;
        std::vector<uint64_t> val_idx;
        train_idx.reserve(static_cast<size_t>(total_n));
        val_idx.reserve(static_cast<size_t>(total_n / 18 + 64));

        const uint64_t recent_start = (cfg.recent_window > 0 && total_n > cfg.recent_window)
            ? (total_n - cfg.recent_window) : 0ULL;

        for (uint64_t i = 0; i < total_n; ++i) {
            const Sample32& s = ring.at(i);
            if (s.weight_q8 == 0u || (s.P == 0ULL && s.O == 0ULL)) continue;
            const uint64_t pair_id = i >> 1;
            const uint64_t h = splitmix64(pair_id ^ 0x9E3779B97F4A7C15ULL);
            if ((h % 20ULL) == 0ULL) {
                val_idx.push_back(i);
            } else {
                train_idx.push_back(i);
                // Rebalance midgame (ply 12..39) & thin 1-ply stages (ply 34..39) against 66% endgame skew
                if (s.ply >= 12u && s.ply <= 39u) {
                    train_idx.push_back(i);
                    if (s.ply >= 34u && s.ply <= 39u) {
                        train_idx.push_back(i);
                    }
                } else if (cfg.recent_ratio > 0.0f && i >= recent_start &&
                    ((h >> 8) % 100ULL) < static_cast<uint64_t>(cfg.recent_ratio * 100.0f)) {
                    train_idx.push_back(i);
                }
            }
        }
        if (train_idx.empty() || val_idx.empty()) return rep;
        rep.train_count = train_idx.size();
        rep.val_count   = val_idx.size();

        // Float32 working parameters per stage
        struct StageFP32 {
            std::vector<float> w;
            std::vector<float> w_g2;
            float bias    = 0.0f;
            float bias_g2 = 1.0e-4f;

            float nl_w1[kNlHidden][kNumGroups]{};
            float nl_w1_g2[kNlHidden][kNumGroups]{};
            float nl_b1[kNlHidden]{};
            float nl_b1_g2[kNlHidden]{};
            float nl_w2[kNlHidden]{};
            float nl_w2_g2[kNlHidden]{};
            bool  nl_enabled = false;

            std::vector<float> var;
            std::vector<float> var_g2;

            StageFP32()
                : w(kTotalStates, 0.0f),
                  w_g2(kTotalStates, 1.0e-4f),
                  var(kVarStates, 0.0f),
                  var_g2(kVarStates, 1.0e-3f) {
                for (int j = 0; j < kNlHidden; ++j) {
                    nl_b1_g2[j] = 1.0e-4f;
                    nl_w2_g2[j] = 1.0e-4f;
                    for (int k = 0; k < kNumGroups; ++k) nl_w1_g2[j][k] = 1.0e-4f;
                }
            }
        };

        std::vector<StageFP32> stages(kNumStages);
        const auto& tbl = EvalT::tables();

        auto forward_linear = [&](const StageFP32& st, const uint16_t eff[kNumPatterns],
                                  float g_out[kNumGroups]) noexcept -> float {
            float sum = st.bias;
            for (int grp = 0; grp < kNumGroups; ++grp) {
                const int base = grp * kGroupSize;
                float gs = 0.0f;
                for (int i = 0; i < kGroupSize; ++i) {
                    gs += st.w[tbl.w_off[static_cast<size_t>(base + i)] + eff[base + i]];
                }
                g_out[grp] = gs;
                sum += gs;
            }
            return sum;
        };

        auto forward_nl = [&](const StageFP32& st, const float g_in[kNumGroups],
                              float a_out[kNlHidden], float s_out[kNlHidden]) noexcept -> float {
            float x[kNumGroups];
            for (int k = 0; k < kNumGroups; ++k) {
                x[k] = std::clamp(g_in[k], -31.875f, 31.875f);
            }
            float nl = 0.0f;
            for (int j = 0; j < kNlHidden; ++j) {
                float z = st.nl_b1[j];
                for (int k = 0; k < kNumGroups; ++k) z += st.nl_w1[j][k] * x[k];
                const float a = std::clamp(z, 0.0f, 15.875f);
                const float s = 0.5f * a * a;
                a_out[j] = a;
                s_out[j] = s;
                nl += st.nl_w2[j] * s;
            }
            return nl;
        };

        auto evaluate_val = [&](bool use_nl, std::array<double, kNumStages>* per_stage_mae = nullptr) -> P2CoreValReport {
            P2CoreValReport vr{};
            double sum_abs = 0.0, sum_sq = 0.0, mid_abs = 0.0;
            uint64_t mid_n = 0;
            std::array<double, kNumStages> st_abs{};
            std::array<uint64_t, kNumStages> st_n{};

            for (uint64_t idx : val_idx) {
                const Sample32& s = ring.at(idx);
                double target = 0.0;
                (void)EoFmTrainer::compute_sample_weight_and_target(s, target);
                const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                const int st_id = EvalT::stage_for_ply(ply);
                uint16_t eff[kNumPatterns];
                EvalT::extract_indices(s.P, s.O, eff);
                float g[kNumGroups];
                float pred = forward_linear(stages[static_cast<size_t>(st_id)], eff, g);
                if (use_nl && stages[static_cast<size_t>(st_id)].nl_enabled) {
                    float a[kNlHidden], sv[kNlHidden];
                    pred += forward_nl(stages[static_cast<size_t>(st_id)], g, a, sv);
                }
                const double err = std::abs(static_cast<double>(pred) - target);
                sum_abs += err;
                sum_sq  += err * err;
                st_abs[static_cast<size_t>(st_id)] += err;
                st_n[static_cast<size_t>(st_id)]   += 1ULL;
                if (ply >= 20 && ply <= 30) {
                    mid_abs += err;
                    ++mid_n;
                }
            }
            vr.count = val_idx.size();
            vr.overall_mae_discs = sum_abs / static_cast<double>(vr.count);
            vr.overall_rmse      = std::sqrt(sum_sq / static_cast<double>(vr.count));
            vr.mid20_30_mae      = (mid_n > 0) ? (mid_abs / static_cast<double>(mid_n)) : 0.0;
            if (per_stage_mae) {
                for (int st = 0; st < kNumStages; ++st) {
                    (*per_stage_mae)[static_cast<size_t>(st)] =
                        (st_n[static_cast<size_t>(st)] > 0)
                        ? (st_abs[static_cast<size_t>(st)] / static_cast<double>(st_n[static_cast<size_t>(st)]))
                        : 0.0;
                }
            }
            return vr;
        };

        auto symmetrize_fp32_w = [&]() {
            uint32_t pow3_arr[11];
            pow3_arr[0] = 1;
            for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;
            for (int tid = 0; tid < EvalT::kNumTypes; ++tid) {
                const auto& ts = tbl.types[static_cast<size_t>(tid)];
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
                std::vector<double> w_sum(sc, 0.0);
                std::vector<uint32_t> w_cnt(sc, 0);
                for (int st = 0; st < kNumStages; ++st) {
                    float* wp = stages[static_cast<size_t>(st)].w.data() + ts.w_offset;
                    std::fill(w_sum.begin(), w_sum.end(), 0.0);
                    std::fill(w_cnt.begin(), w_cnt.end(), 0u);
                    for (uint32_t s = 0; s < sc; ++s) {
                        w_sum[canon[s]] += static_cast<double>(wp[s]);
                        w_cnt[canon[s]] += 1u;
                    }
                    for (uint32_t s = 0; s < sc; ++s) {
                        wp[s] = static_cast<float>(w_sum[canon[s]] / static_cast<double>(w_cnt[canon[s]]));
                    }
                }
            }
        };

        // ---------------------------------------------------------------------
        // Phase 1: 64-pattern linear weights (Huber + AdaGrad + D4 sym)
        // ---------------------------------------------------------------------
        const int n_threads = std::max(1, cfg.num_threads);
        std::vector<uint64_t> order = train_idx;
        for (int ep = 0; ep < cfg.phase1_epochs; ++ep) {
            std::shuffle(order.begin(), order.end(), rng_);
            const float prog = (cfg.phase1_epochs > 1)
                ? static_cast<float>(ep) / static_cast<float>(cfg.phase1_epochs - 1) : 1.0f;
            const float lr = cfg.p1_lr_start + (cfg.p1_lr_end - cfg.p1_lr_start) * prog;

            const size_t step = static_cast<size_t>(std::max(256, cfg.batch_size));
            for (size_t b0 = 0; b0 < order.size(); b0 += step) {
                const size_t b1 = std::min(order.size(), b0 + step);
                const size_t bn = b1 - b0;

                struct GradEntry { uint8_t st; uint32_t off; float g; };
                std::vector<std::vector<GradEntry>> t_grads(static_cast<size_t>(n_threads));
                std::vector<std::array<float, kNumStages>> t_bias(static_cast<size_t>(n_threads));

                auto worker = [&](int tid) {
                    const size_t s0 = b0 + (bn * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                    const size_t s1 = b0 + (bn * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                    auto& out = t_grads[static_cast<size_t>(tid)];
                    out.reserve((s1 - s0) * kNumPatterns);
                    auto& bg = t_bias[static_cast<size_t>(tid)];
                    bg.fill(0.0f);

                    for (size_t i = s0; i < s1; ++i) {
                        const Sample32& s = ring.at(order[i]);
                        double target_d = 0.0;
                        const float wt = static_cast<float>(EoFmTrainer::compute_sample_weight_and_target(s, target_d));
                        const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                        const int st_id = EvalT::stage_for_ply(ply);
                        uint16_t eff[kNumPatterns];
                        EvalT::extract_indices(s.P, s.O, eff);
                        float g[kNumGroups];
                        const float pred = forward_linear(stages[static_cast<size_t>(st_id)], eff, g);
                        const float diff = pred - static_cast<float>(target_d);
                        const float hgrad = (std::abs(diff) <= cfg.huber_delta)
                            ? diff : (diff > 0.0f ? cfg.huber_delta : -cfg.huber_delta);
                        const float g_scaled = (wt * hgrad) / static_cast<float>(kNumPatterns);
                        bg[static_cast<size_t>(st_id)] += g_scaled;
                        for (int p = 0; p < kNumPatterns; ++p) {
                            out.push_back(GradEntry{
                                static_cast<uint8_t>(st_id),
                                tbl.w_off[static_cast<size_t>(p)] + eff[p],
                                g_scaled
                            });
                        }
                    }
                };

                if (n_threads == 1) {
                    worker(0);
                } else {
                    std::vector<std::thread> ths;
                    ths.reserve(static_cast<size_t>(n_threads));
                    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker, t);
                    for (auto& th : ths) th.join();
                }

                // Deterministic merge & AdaGrad update
                for (int st = 0; st < kNumStages; ++st) {
                    float gb = 0.0f;
                    for (int t = 0; t < n_threads; ++t) gb += t_bias[static_cast<size_t>(t)][static_cast<size_t>(st)];
                    gb /= static_cast<float>(bn);
                    if (gb != 0.0f) {
                        stages[static_cast<size_t>(st)].bias_g2 += gb * gb;
                        stages[static_cast<size_t>(st)].bias -= lr * gb / std::sqrt(stages[static_cast<size_t>(st)].bias_g2);
                    }
                }
                for (int t = 0; t < n_threads; ++t) {
                    for (const auto& ge : t_grads[static_cast<size_t>(t)]) {
                        auto& st = stages[static_cast<size_t>(ge.st)];
                        const float g_reg = ge.g + cfg.l2_reg * st.w[ge.off];
                        st.w_g2[ge.off] += g_reg * g_reg;
                        st.w[ge.off] = std::clamp(
                            st.w[ge.off] - lr * g_reg / std::sqrt(st.w_g2[ge.off]),
                            -31.5f, 31.5f
                        );
                    }
                }
            }
            symmetrize_fp32_w();
            // Same-parity adjacent stage smoothing (st-2, st+2) to regularize sparse 10-cell states
            const float alpha_adj = (ep + 1 < cfg.phase1_epochs) ? 0.08f : 0.03f;
            std::vector<std::vector<float>> prev_w(kNumStages);
            for (int st = 0; st < kNumStages; ++st) prev_w[static_cast<size_t>(st)] = stages[static_cast<size_t>(st)].w;
            for (int st = 0; st < kNumStages; ++st) {
                const bool has_lo = (st >= 2);
                const bool has_hi = (st + 2 < kNumStages);
                if (!has_lo && !has_hi) continue;
                auto& dst = stages[static_cast<size_t>(st)].w;
                for (int i = 0; i < kTotalStates; ++i) {
                    float nbr = 0.0f;
                    int cnt = 0;
                    if (has_lo) { nbr += prev_w[static_cast<size_t>(st - 2)][static_cast<size_t>(i)]; ++cnt; }
                    if (has_hi) { nbr += prev_w[static_cast<size_t>(st + 2)][static_cast<size_t>(i)]; ++cnt; }
                    nbr /= static_cast<float>(cnt);
                    dst[static_cast<size_t>(i)] = (1.0f - alpha_adj) * prev_w[static_cast<size_t>(st)][static_cast<size_t>(i)] + alpha_adj * nbr;
                }
            }
        }

        // Recalibrate per-stage linear unit slope & bias on validation set
        {
            struct SlStat { double sy=0, sp=0, spp=0, syp=0; int n=0; };
            std::array<SlStat, kNumStages> ss{};
            for (uint64_t idx : val_idx) {
                const Sample32& s = ring.at(idx);
                double y = 0.0;
                (void)EoFmTrainer::compute_sample_weight_and_target(s, y);
                const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                const int st_id = EvalT::stage_for_ply(ply);
                uint16_t eff[kNumPatterns];
                EvalT::extract_indices(s.P, s.O, eff);
                float g[kNumGroups];
                const double p = static_cast<double>(forward_linear(stages[static_cast<size_t>(st_id)], eff, g));
                auto& a = ss[static_cast<size_t>(st_id)];
                a.sy += y; a.sp += p; a.spp += p * p; a.syp += y * p; a.n++;
            }
            for (int st_id = 0; st_id < kNumStages; ++st_id) {
                const auto& a = ss[static_cast<size_t>(st_id)];
                if (a.n < 64) continue;
                const double my = a.sy / a.n, mp = a.sp / a.n;
                const double vp = a.spp / a.n - mp * mp;
                if (vp < 1.0) continue;
                const double slope = std::clamp((a.syp / a.n - my * mp) / vp, 0.85, 1.25);
                const double shift = my - slope * mp;
                auto& st = stages[static_cast<size_t>(st_id)];
                for (float& wv : st.w) wv = std::clamp(static_cast<float>(wv * slope), -31.5f, 31.5f);
                st.bias = static_cast<float>(st.bias * slope + shift);
            }
        }
        std::array<double, kNumStages> p1_st_mae{};
        rep.phase1_val = evaluate_val(false, &p1_st_mae);

        // ---------------------------------------------------------------------
        // Phase 2a: L1 Spatial-Group Nonlinear Head (8 -> 8 SCReLU -> 1)
        //           Zero-initialized W2 residual; enabled per-stage only if Val MAE improves
        // ---------------------------------------------------------------------
        if (cfg.train_nl_head && cfg.phase2_epochs > 0) {
            std::normal_distribution<float> nd(0.0f, 0.25f);
            for (int st = 0; st < kNumStages; ++st) {
                stages[static_cast<size_t>(st)].nl_enabled = true;
                for (int j = 0; j < kNlHidden; ++j) {
                    stages[static_cast<size_t>(st)].nl_b1[j] = 0.0f;
                    stages[static_cast<size_t>(st)].nl_w2[j] = 0.0f; // strict zero-init residual
                    for (int k = 0; k < kNumGroups; ++k) {
                        stages[static_cast<size_t>(st)].nl_w1[j][k] = nd(rng_);
                    }
                }
            }

            for (int ep = 0; ep < cfg.phase2_epochs; ++ep) {
                std::shuffle(order.begin(), order.end(), rng_);
                const float prog = (cfg.phase2_epochs > 1)
                    ? static_cast<float>(ep) / static_cast<float>(cfg.phase2_epochs - 1) : 1.0f;
                const float lr = cfg.p2_lr_start + (cfg.p2_lr_end - cfg.p2_lr_start) * prog;

                const size_t step = static_cast<size_t>(std::max(256, cfg.batch_size));
                for (size_t b0 = 0; b0 < order.size(); b0 += step) {
                    const size_t b1 = std::min(order.size(), b0 + step);
                    const size_t bn = b1 - b0;

                    struct NlGrad {
                        float w1[kNlHidden][kNumGroups]{};
                        float b1[kNlHidden]{};
                        float w2[kNlHidden]{};
                    };
                    std::vector<std::array<NlGrad, kNumStages>> t_nl(static_cast<size_t>(n_threads));

                    auto worker = [&](int tid) {
                        const size_t s0 = b0 + (bn * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                        const size_t s1 = b0 + (bn * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                        auto& ng = t_nl[static_cast<size_t>(tid)];

                        for (size_t i = s0; i < s1; ++i) {
                            const Sample32& s = ring.at(order[i]);
                            double target_d = 0.0;
                            const float wt = static_cast<float>(EoFmTrainer::compute_sample_weight_and_target(s, target_d));
                            const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                            const int st_id = EvalT::stage_for_ply(ply);
                            uint16_t eff[kNumPatterns];
                            EvalT::extract_indices(s.P, s.O, eff);
                            float g[kNumGroups], a[kNlHidden], sv[kNlHidden];
                            const float lin = forward_linear(stages[static_cast<size_t>(st_id)], eff, g);
                            const float nl  = forward_nl(stages[static_cast<size_t>(st_id)], g, a, sv);
                            const float diff = (lin + nl) - static_cast<float>(target_d);
                            const float hgrad = (std::abs(diff) <= cfg.huber_delta)
                                ? diff : (diff > 0.0f ? cfg.huber_delta : -cfg.huber_delta);
                            const float dL_dy = (wt * hgrad) / static_cast<float>(bn);

                            float x[kNumGroups];
                            for (int k = 0; k < kNumGroups; ++k) x[k] = std::clamp(g[k], -31.875f, 31.875f);

                            auto& stg = ng[static_cast<size_t>(st_id)];
                            const auto& st = stages[static_cast<size_t>(st_id)];
                            for (int j = 0; j < kNlHidden; ++j) {
                                stg.w2[j] += dL_dy * sv[j];
                                if (a[j] > 0.0f && a[j] < 15.875f) {
                                    // d(0.5 * a^2)/da = a
                                    const float dL_dz = dL_dy * st.nl_w2[j] * a[j];
                                    stg.b1[j] += dL_dz;
                                    for (int k = 0; k < kNumGroups; ++k) {
                                        stg.w1[j][k] += dL_dz * x[k];
                                    }
                                }
                            }
                        }
                    };

                    if (n_threads == 1) {
                        worker(0);
                    } else {
                        std::vector<std::thread> ths;
                        ths.reserve(static_cast<size_t>(n_threads));
                        for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker, t);
                        for (auto& th : ths) th.join();
                    }

                    for (int st_id = 0; st_id < kNumStages; ++st_id) {
                        auto& st = stages[static_cast<size_t>(st_id)];
                        for (int j = 0; j < kNlHidden; ++j) {
                            float gw2 = 0.0f, gb1 = 0.0f;
                            for (int t = 0; t < n_threads; ++t) {
                                gw2 += t_nl[static_cast<size_t>(t)][static_cast<size_t>(st_id)].w2[j];
                                gb1 += t_nl[static_cast<size_t>(t)][static_cast<size_t>(st_id)].b1[j];
                            }
                            gw2 += 1.0e-4f * st.nl_w2[j];
                            st.nl_w2_g2[j] += gw2 * gw2;
                            st.nl_w2[j] = std::clamp(st.nl_w2[j] - lr * gw2 / std::sqrt(st.nl_w2_g2[j]), -3.0f, 3.0f);

                            st.nl_b1_g2[j] += gb1 * gb1;
                            st.nl_b1[j] = std::clamp(st.nl_b1[j] - lr * gb1 / std::sqrt(st.nl_b1_g2[j]), -16.0f, 16.0f);

                            for (int k = 0; k < kNumGroups; ++k) {
                                float gw1 = 0.0f;
                                for (int t = 0; t < n_threads; ++t) {
                                    gw1 += t_nl[static_cast<size_t>(t)][static_cast<size_t>(st_id)].w1[j][k];
                                }
                                gw1 += 1.0e-4f * st.nl_w1[j][k];
                                st.nl_w1_g2[j][k] += gw1 * gw1;
                                st.nl_w1[j][k] = std::clamp(st.nl_w1[j][k] - lr * gw1 / std::sqrt(st.nl_w1_g2[j][k]), -4.0f, 4.0f);
                            }
                        }
                    }
                }
            }

            std::array<double, kNumStages> p2_st_mae{};
            (void)evaluate_val(true, &p2_st_mae);
            int enabled_cnt = 0;
            for (int st = 0; st < kNumStages; ++st) {
                if (p2_st_mae[static_cast<size_t>(st)] + 1.0e-4 < p1_st_mae[static_cast<size_t>(st)]) {
                    stages[static_cast<size_t>(st)].nl_enabled = true;
                    ++enabled_cnt;
                } else {
                    stages[static_cast<size_t>(st)].nl_enabled = false;
                }
            }
            rep.nl_stages_enabled = enabled_cnt;
            rep.phase2_val = evaluate_val(true);
        } else {
            rep.phase2_val = rep.phase1_val;
        }

        // ---------------------------------------------------------------------
        // Phase 2b: Split uint8_t Heteroscedastic Uncertainty (var) on Val/OOF
        // ---------------------------------------------------------------------
        if (cfg.train_sigma && cfg.sigma_epochs > 0) {
            std::vector<uint64_t> sig_order = val_idx;
            for (int ep = 0; ep < cfg.sigma_epochs; ++ep) {
                std::shuffle(sig_order.begin(), sig_order.end(), rng_);
                for (uint64_t idx : sig_order) {
                    const Sample32& s = ring.at(idx);
                    double target_d = 0.0;
                    (void)EoFmTrainer::compute_sample_weight_and_target(s, target_d);
                    const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                    const int st_id = EvalT::stage_for_ply(ply);
                    uint16_t eff[kNumPatterns];
                    EvalT::extract_indices(s.P, s.O, eff);
                    auto& st = stages[static_cast<size_t>(st_id)];
                    float g[kNumGroups];
                    float pred = forward_linear(st, eff, g);
                    if (st.nl_enabled) {
                        float a[kNlHidden], sv[kNlHidden];
                        pred += forward_nl(st, g, a, sv);
                    }
                    const float err = pred - static_cast<float>(target_d);
                    const float target_var = std::min(err * err, 36.0f);

                    float pred_var = 0.0f;
                    for (int i = 0; i < kVarInsts; ++i) {
                        const uint8_t p = tbl.var_pat_idx[static_cast<size_t>(i)];
                        pred_var += st.var[tbl.var_off[static_cast<size_t>(i)] + eff[p]];
                    }
                    const float grad = (pred_var - target_var) / static_cast<float>(kVarInsts);
                    for (int i = 0; i < kVarInsts; ++i) {
                        const uint8_t p = tbl.var_pat_idx[static_cast<size_t>(i)];
                        const uint32_t vo = tbl.var_off[static_cast<size_t>(i)] + eff[p];
                        st.var_g2[vo] += grad * grad;
                        st.var[vo] = std::clamp(
                            st.var[vo] - cfg.sigma_lr * grad / std::sqrt(st.var_g2[vo]),
                            0.0f, 3.98f
                        );
                    }
                }
            }
            double s_sq = 0.0;
            for (uint64_t idx : val_idx) {
                const Sample32& s = ring.at(idx);
                double target_d = 0.0;
                (void)EoFmTrainer::compute_sample_weight_and_target(s, target_d);
                const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                const int st_id = EvalT::stage_for_ply(ply);
                uint16_t eff[kNumPatterns];
                EvalT::extract_indices(s.P, s.O, eff);
                const auto& st = stages[static_cast<size_t>(st_id)];
                float g[kNumGroups];
                float pred = forward_linear(st, eff, g);
                if (st.nl_enabled) {
                    float a[kNlHidden], sv[kNlHidden];
                    pred += forward_nl(st, g, a, sv);
                }
                float pv = 0.0f;
                for (int i = 0; i < kVarInsts; ++i) {
                    const uint8_t p = tbl.var_pat_idx[static_cast<size_t>(i)];
                    pv += st.var[tbl.var_off[static_cast<size_t>(i)] + eff[p]];
                }
                const double diff_sig = std::sqrt(std::max(0.0, static_cast<double>(pv))) - std::abs(static_cast<double>(pred) - target_d);
                s_sq += diff_sig * diff_sig;
            }
            rep.sigma_rmse_discs = std::sqrt(s_sq / static_cast<double>(val_idx.size()));
        }

        // ---------------------------------------------------------------------
        // Quantize to P2CoreEval::Weights, symmetrize, verify RMS, and save
        // ---------------------------------------------------------------------
        auto qw = std::make_shared<EvalT::Weights>();
        for (int st_id = 0; st_id < kNumStages; ++st_id) {
            const auto& src = stages[static_cast<size_t>(st_id)];
            auto& dst       = qw->stages[static_cast<size_t>(st_id)];
            dst.linear_bias = static_cast<int32_t>(std::llround(static_cast<double>(src.bias) * EvalT::kWeightScaleQ3));
            for (int i = 0; i < kTotalStates; ++i) {
                const long v = std::lround(static_cast<double>(src.w[static_cast<size_t>(i)]) * EvalT::kWeightScaleQ3);
                dst.w[i] = static_cast<int16_t>(std::clamp<long>(v, -32767L, 32767L));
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
            for (int i = 0; i < kVarStates; ++i) {
                const long vq = std::lround(static_cast<double>(src.var[static_cast<size_t>(i)]) * EvalT::kVarScaleQ6);
                dst.var[i] = static_cast<uint8_t>(std::clamp<long>(vq, 0L, 255L));
            }
        }
        qw->symmetrize();

        // Quantization RMS audit on val subset
        EvalT qeval(qw, true, true);
        double q_sq = 0.0;
        const size_t q_n = std::min<size_t>(val_idx.size(), 4096u);
        for (size_t i = 0; i < q_n; ++i) {
            const Sample32& s = ring.at(val_idx[i]);
            const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
            const int st_id = EvalT::stage_for_ply(ply);
            uint16_t eff[kNumPatterns];
            EvalT::extract_indices(s.P, s.O, eff);
            float g[kNumGroups];
            float fp = forward_linear(stages[static_cast<size_t>(st_id)], eff, g);
            if (stages[static_cast<size_t>(st_id)].nl_enabled) {
                float a[kNlHidden], sv[kNlHidden];
                fp += forward_nl(stages[static_cast<size_t>(st_id)], g, a, sv);
            }
            qeval.reset(s.P, s.O);
            const double qp = static_cast<double>(qeval.evaluate(s.P, s.O, ply).score) / static_cast<double>(SCORE_UNIT);
            const double d = qp - static_cast<double>(fp);
            q_sq += d * d;
        }
        rep.quant_rms_discs = std::sqrt(q_sq / static_cast<double>(std::max<size_t>(1, q_n)));
        rep.quant_passed    = (rep.quant_rms_discs < 0.25);
        rep.saved           = qw->save(out_path);
        rep.elapsed_sec     = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return rep;
    }

private:
    static inline uint64_t splitmix64(uint64_t x) noexcept {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    std::mt19937_64 rng_;
};

} // namespace p2c::train
