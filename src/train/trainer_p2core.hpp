#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "core/thread_pool.hpp"
#include "eval/eval_p2core.hpp"
#include "train/ring_buffer.hpp"
#include "train/mlp_complete.hpp"
#include "train/trainer_eofm.hpp"

namespace p2c::train {

struct P2CoreTrainConfig {
    int      num_threads    = 4;
    int      batch_size     = 4096;
    int      phase1_epochs  = 6;
    int      phase2_epochs  = 3;
    int      sigma_epochs   = 5;
    float    p1_lr_start    = 0.025f; // AdamW peak LR for sparse pattern tables
    float    p1_lr_end      = 0.001f;
    float    p2_lr_start    = 0.010f;
    float    p2_lr_end      = 0.001f;
    float    sigma_lr       = 0.025f;
    int      num_stages     = 22;
    float    l2_reg         = 2.5e-4f; // Fine-22 (or default) child residual WD
    float    parent_l2_reg  = 1.0e-4f; // Fine-22 (or default) parent sub-tuple WD
    float    wd_mid22       = 1.5e-4f; // Mid-22 child WD (when num_stages == 60)
    float    wd_fine60      = 4.0e-4f; // Fine-60 child WD (when num_stages == 60)
    float    wd_p_mid22     = 8.0e-5f; // Mid-22 parent WD (when num_stages == 60)
    float    wd_p_fine60    = 1.5e-4f; // Fine-60 parent WD (when num_stages == 60)
    float    wd_glob        = 2.0e-5f; // Global-1 child WD
    float    wd_c6          = 6.0e-5f; // Coarse-6 child WD
    float    wd_p_glob      = 1.0e-5f; // Global-1 parent WD
    float    wd_p_c6        = 4.0e-5f; // Coarse-6 parent WD
    float    pair_weight    = 0.25f;   // PairRank logistic loss weight on Sample32 pairs
    float    huber_delta    = 6.0f;
    float    gen_half_life  = 0.0f;    // Deprecated (0 = disabled; ring write-order recency is used instead)
    float    gen_min_weight = 0.20f;   // Compat only
    bool     use_wdl_loss   = true;    // Band-scheduled Huber + WDL sigmoid cross-entropy hybrid loss
    float    recent_ratio   = 0.0f;
    uint64_t recent_window  = 0ULL;
    bool     train_nl_head  = true;
    bool     train_sigma    = true;
    bool     apply_unit_slope     = false; // Optional per-stage OLS slope recalibration (AdamW only; default OFF)
    bool     use_pcg              = false;
    int      pcg_outer            = 6;
    int      pcg_inner            = 12;
    uint64_t tail_window          = 0ULL;  // 0 = disabled; applies only to primary ring [0..N1)
    float    old_weight           = 0.25f;
    float    d4_leaf_weight       = 0.15f;
    bool     skip_d4_leaves       = false;
    bool     pcg_close_weight     = false;
    float    pcg_wdl_alpha        = 0.15f;
    float    pcg_lam0             = 3.0f;
    float    pcg_lameven          = 16.0f;
    float    pcg_lamodd           = 2.0f;
    bool     pcg_hier             = true;  // E15-A: 8c shared parent + Star-Schur + Stage-Thomas
    // Phase E19-A: Multi-Scale Hier-IRLS-PCG v2 (Global-1 + Coarse-6 + Fine-60) & Child Stage-Thomas
    bool     pcg_multiscale       = true;  // n_stages==60 -> Global-1 (blk 66) + Coarse-6 (blk 60..65)
    bool     pcg_child_thomas     = true;  // Child residual Even/Odd Stage-Thomas preconditioner (strict SPD)
    float    pcg_lam0_glob_p      = 0.5f;  // Global-1 parent L2
    float    pcg_lam0_glob_c      = 3.0f;  // Global-1 large child L2
    float    pcg_lam0_glob_s      = 1.0f;  // Global-1 small child L2
    float    pcg_lam0_c6_p        = 2.0f;  // Coarse-6 parent L2
    float    pcg_lam0_c6_c        = 10.0f; // Coarse-6 large child L2
    float    pcg_lam0_c6_s        = 3.0f;  // Coarse-6 small child L2
    float    pcg_lam_c6_adj       = 12.0f; // Coarse-6 adjacent-band smoothing
    float    pcg_lam0_parent      = 6.0f;  // Fine-60 parent L2 (legacy --no-pcg-multiscale: 1.0)
    float    pcg_lameven_parent   = 30.0f;
    float    pcg_lam0_child       = 24.0f; // Fine-60 large child L2 (legacy --no-pcg-multiscale: 6.0)
    float    pcg_lameven_child    = 24.0f;
    float    pcg_lam0_small       = 8.0f;  // Fine-60 small child L2 (legacy --no-pcg-multiscale: 2.0)
    float    pcg_lam0_surplus     = 0.75f;
    // Phase E19-A: Target-Calibrated Bounded PairRank
    bool     pcg_pair_bounded     = true;  // Target-calibrated asymmetric Huber PairRank
    float    pcg_pair_weight      = 0.25f;
    float    pcg_pair_delta       = 2.0f;  // Bounded PairRank Huber delta (discs)
    float    pcg_pair_over_eps    = 0.10f; // Over-stretch damping for margin >= dy_target
    float    pcg_pair_tau         = 3.0f;
    // Phase E19-A: Continuous w_fin midgame target blend
    bool     continuous_w_fin     = true;
    uint64_t extra_tail_window    = 0ULL;
    float    extra_weight         = 1.0f;
    bool     extra_skip_d4_leaves = false;
    // Phase E19-A: 2nd extra ring (4-ring integration)
    uint64_t extra2_tail_window   = 0ULL;
    float    extra2_weight        = 1.0f;
    bool     extra2_skip_d4_leaves = false;
    // Phase E31: 3rd extra ring (5-ring integration)
    uint64_t extra3_tail_window   = 0ULL;
    float    extra3_weight        = 1.0f;
    bool     extra3_skip_d4_leaves = false;
    // Phase E39: 4th extra ring (6-ring integration, e.g. reanalyze ring)
    uint64_t extra4_tail_window    = 0ULL;
    float    extra4_weight         = 1.0f;
    bool     extra4_skip_d4_leaves = false;
    bool     extra4_skip_distill   = false;
    bool     no_d4_leaf_boost     = false;
    // Phase E17: opening DAG ring integration
    float    dag_weight           = 1.0f;
    int      dag_replace_ply      = 9;
    // Phase E15-B: Table-domain small MLP rare-state completion + MAP PCG refit
    bool     mlp_complete         = false;
    int      mlp_hidden           = 48;
    int      mlp_epochs           = 25;
    int      mlp_min_obs          = 5;
    float    mlp_kappa            = -1.0f;
    bool     mlp_map_pcg          = true;
    int      mlp_map_inner        = 10;
    // Phase E22-A: Stage-wise 3-group power-of-2 shifts + Fine-60 D4 canonical single-layer STE QAT
    bool     enable_qat           = true;
    int      qat_epochs           = 2;
    float    qat_lr_start         = 0.004f;
    float    qat_lr_end           = 0.0004f;
    float    qat_pair_weight      = 0.40f;
    float    qat_anchor_reg       = 5.0e-4f;
    float    qat_sat_penalty      = 0.05f;
    bool     qat_stage_shifts     = true;
    // Phase E25: RCR ListCE(sigma), Zipf endgame weight suppression, TreeStrap one-sided bound weight
    bool     use_rcr_pair         = false; // E25-4a: Regression-Compatible Ranking ListCE(sigmoid)
    float    eg_weight_scale      = 1.00f; // E25-4b: Weight multiplier for ply >= 42 (<=18e exact zone)
    float    treestrap_weight     = 0.50f; // E25-3: Weight scale for TreeStrap one-sided bound samples
    // Phase E28: 5-type 8-cell + 4-global Folded-FM k=16/8 + HL-Gauss 33-bin aux head
    bool     train_folded_fm      = false;
    int      fm_rank              = 16; // 8 or 16
    int      fm_epochs            = 3;
    float    fm_lr_start          = 0.015f;
    float    fm_lr_end            = 0.001f;
    float    fm_l2_reg            = 5.0e-4f;
    float    fm_hl_weight         = 0.15f;
    // Phase E30-A: LP-FT Stage-3 Joint fine-tuning (unfreeze D4-canonical linear + FM + HL-Gauss)
    int      fm_joint_epochs       = 0;       // 0 = disabled (exact backward compatibility)
    float    fm_joint_lr_start     = 0.0020f; // FM/HL cosine LR start for Joint FT
    float    fm_joint_lr_end       = 0.0003f; // FM/HL cosine LR end for Joint FT
    float    fm_joint_lin_lr_ratio = 0.20f;   // Linear AdamW LR = lr_fm * ratio (conservative LP-FT)
    float    fm_joint_anchor_reg   = 5.0e-4f; // L2 anchor toward Phase 1 linear weights (WD=0 on linear)
    // Phase E30-B: Stage-modulated Pairwise Bilinear (gamma) + Linear (beta) + Joint PairRank
    bool     fm_v2_head            = false;
    float    fm_joint_pair_weight  = 0.30f;   // PairRank loss weight during Phase 2.5 Joint FT (0 = off)
    // Phase E31: D4-equivariant Dual Ownership Auxiliary Head (Global 10-orbit + Local 64-target, 0 ns inference)
    float    fm_own_weight         = 0.0f;    // 0 = disabled (exact backward compatibility); recommended 0.25f
    // Phase E32-A: H=16 Dual-SCReLU Zero-L2 NNUE residual head + toggleable Exact Mobility
    bool     train_dual_screlu     = false;   // Mutually exclusive with train_folded_fm
    bool     ds_exact_mob          = true;    // false (--no-exact-mob): pure Dual-SCReLU (+0.7 ns, 0 get_moves)
    int      ds_rank               = 16;      // Phase E41: Dual-SCReLU hidden rank (16 or 32; default 16 = 0-bit compat)
    bool     ds_l2                 = false;   // Phase E42: Enable L2(16, SCReLU) + Skip head (requires ds_rank == 32)
    bool     ds_pat8               = false;   // Phase E42: Enable 8-type Dual-SCReLU (+T8,T9,T13; requires V3 & ds_rank == 32)
    // Phase E38: Pure Tabula-Rasa Multi-Teacher GLS Self-Distillation + Close-Weight + QAT EMA/Dampening
    std::vector<std::string> distill_teachers;      // Comma-separated same-arch .p2z paths (empty = disabled, max 8)
    float    distill_alpha        = 0.50f;          // Max soft teacher blend weight for ply < distill_max_ply
    float    distill_tau_u        = 3.50f;          // Uncertainty gate std scale in discs (0 = constant alpha)
    int      distill_max_ply      = 42;             // Strictly alpha_kd=0 for ply >= distill_max_ply (protect exact EG)
    float    distill_hl_alpha     = 0.50f;          // Mixture HL-Gauss teacher weight (0 = standard hard HL-Gauss)
    bool     adamw_close_weight   = false;          // Apply close-game weight u(y)=max(0.20, 1/(1+(y/15)^2)) to AdamW/FM/DS/QAT
    float    qat_dampen           = 0.0f;           // Nagel ICML 2022 bin-center oscillation dampening lambda (0 = off, rec 0.02)
    float    qat_ema_decay        = 0.0f;           // FP32 EMA decay during QAT (0 = off, rec 0.995)
    // Phase E38-B: Endgame-safe close-weight, QAT 1-ply Bellman Jitter regularization, Power-2.5 WDL
    int      close_weight_max_ply = 60;             // Apply adamw_close_weight only for ply < max_ply (rec: 40)
    float    close_weight_floor   = 0.20f;          // Minimum weight floor for adamw_close_weight (rec: 0.35)
    float    qat_jitter_weight    = 0.0f;           // QAT 1-ply Bellman path-consistency Huber weight (0 = off, rec: 0.30)
    int      qat_jitter_stride    = 8;              // Deterministic gidx % stride == 0 sampling for QAT jitter [1, 64]
    float    wdl_power_alpha      = 0.0f;           // Optional Power-2.5 WDL blend when !use_wdl_loss (0 = off, rec: 0.25)
    uint64_t seed                 = 0xC0DE6401ULL;
};

// Phase E25: TreeStrap(alpha-beta) bound kind on non-pair S32_OFFPOLICY_TRUNC samples.
// Returns +1 (LOWER: penalize pred < target), -1 (UPPER: penalize pred > target),
// 2 (EXACT interior: two-sided with treestrap_weight), or 0 (normal sample).
inline int sample_ts_bound_kind(const Sample32& s) noexcept {
    if ((s.flags & (S32_PAIR_FIRST | S32_PAIR_SECOND)) == 0u &&
        s.pair_salt == 0u &&
        (s.flags & S32_OFFPOLICY_TRUNC) != 0u) {
        if (s.lambda_q8 == S32_LAM_TS_LOWER) return 1;
        if (s.lambda_q8 == S32_LAM_TS_UPPER) return -1;
        if (s.lambda_q8 == S32_LAM_TS_EXACT) return 2;
    }
    return 0;
}

// Phase E25-4a: CIKM 2023 Proposition 3 RCR ListCE(sigmoid) pair gradient.
inline void eval_rcr_pair_grad(float u1, float u2, float y1, float y2,
                               float tau, float pw,
                               float& out_gu1, float& out_gu2) noexcept {
    const float inv_tau = 1.0f / std::max(tau, 0.25f);
    const float q1 = 1.0f / (1.0f + std::exp(-std::clamp(u1 * inv_tau, -16.0f, 16.0f)));
    const float q2 = 1.0f / (1.0f + std::exp(-std::clamp(u2 * inv_tau, -16.0f, 16.0f)));
    const float S  = q1 + q2 + 1.0e-7f;
    const float t1 = 1.0f / (1.0f + std::exp(-std::clamp(y1 * inv_tau, -16.0f, 16.0f)));
    const float t2 = 1.0f / (1.0f + std::exp(-std::clamp(y2 * inv_tau, -16.0f, 16.0f)));
    const float T  = t1 + t2 + 1.0e-7f;
    const float th1 = t1 / T;
    const float th2 = t2 / T;
    out_gu1 = pw * tau * (1.0f - q1) * (q1 / S - th1);
    out_gu2 = pw * tau * (1.0f - q2) * (q2 / S - th2);
}

struct P2CoreValReport {
    double overall_mae_discs = 0.0;
    double overall_rmse      = 0.0;
    double mid20_30_mae      = 0.0;
    double pair_acc          = 0.0;
    uint64_t count           = 0;
};

struct P2CorePipelineReport {
    uint64_t        train_count       = 0;
    uint64_t        val_count         = 0;
    P2CoreValReport phase1_val{};
    P2CoreValReport phase2_val{};
    int             nl_stages_enabled = 0;
    double          sigma_rmse_discs  = 0.0;
    double          quant_rms_discs   = 0.0;
    bool            quant_passed      = false;
    bool            saved             = false;
    double          elapsed_sec       = 0.0;
    double          pcg_loss_initial  = 0.0;
    double          pcg_loss_final    = 0.0;
    double          phase1_close_mae  = 0.0;
    P2CoreValReport quant_val{};
    double          avg_shift_a       = 7.0;
    double          avg_shift_b       = 6.0;
    double          avg_shift_c       = 6.0;
    double          fm_val_mae_discs  = 0.0;
    int             fm_stages_enabled = 0;
    double          fm_joint_val_mae_discs = 0.0; // Val MAE right after Phase 2.5 (0 if skipped)
    double          eval_jitter_discs      = 0.0; // Final quantized 1-ply eval jitter (ply 12..41, discs)
    double          eval_jitter_eg19_26    = 0.0; // Final quantized 1-ply eval jitter (19..26e / ply 34..41)
    uint64_t        own_sample_count       = 0;   // Valid ownership samples in merged rings
    double          fm_own_val_mae         = 0.0; // Post-FM/Joint val ownership MAE (in [0, 2], 0 if disabled)
};

namespace detail {

template <int HDim = 32>
inline double eval_hl_gauss_33_loss_grad(const float h[HDim],
                                         float target_y,
                                         float weight,
                                         const float hl_w[33][HDim],
                                         const float hl_b[33],
                                         float out_dlogit[33],
                                         float out_dh[HDim]) noexcept {
    constexpr int kBins = 33;
    constexpr double kInvSigRt2 = 1.0 / (3.0 * 1.4142135623730950488);
    double q[kBins]{};
    double q_sum = 0.0;
    for (int b = 0; b < kBins; ++b) {
        const double z = -64.0 + 4.0 * static_cast<double>(b);
        const double cdf_hi = 0.5 * std::erfc(-(z + 2.0 - static_cast<double>(target_y)) * kInvSigRt2);
        const double cdf_lo = 0.5 * std::erfc(-(z - 2.0 - static_cast<double>(target_y)) * kInvSigRt2);
        const double qb = std::max(0.0, cdf_hi - cdf_lo);
        q[b] = qb;
        q_sum += qb;
    }
    const double inv_qs = (q_sum > 1e-12) ? (1.0 / q_sum) : (1.0 / static_cast<double>(kBins));
    double logit[kBins]{};
    double max_l = -1e30;
    for (int b = 0; b < kBins; ++b) {
        q[b] = (q_sum > 1e-12) ? (q[b] * inv_qs) : inv_qs;
        double acc = static_cast<double>(hl_b[b]);
        for (int k = 0; k < HDim; ++k) {
            acc += static_cast<double>(hl_w[b][k]) * static_cast<double>(h[k]);
        }
        logit[b] = acc;
        if (acc > max_l) max_l = acc;
    }
    double p[kBins]{};
    double exp_sum = 0.0;
    for (int b = 0; b < kBins; ++b) {
        const double e = std::exp(logit[b] - max_l);
        p[b] = e;
        exp_sum += e;
    }
    const double inv_es = 1.0 / exp_sum;
    const double log_z  = max_l + std::log(exp_sum);
    double ce = 0.0;
    for (int k = 0; k < HDim; ++k) out_dh[k] = 0.0f;
    for (int b = 0; b < kBins; ++b) {
        const double pb = p[b] * inv_es;
        ce -= q[b] * (logit[b] - log_z);
        const float dl = weight * static_cast<float>(pb - q[b]);
        out_dlogit[b] = dl;
        for (int k = 0; k < HDim; ++k) {
            out_dh[k] += dl * hl_w[b][k];
        }
    }
    return static_cast<double>(weight) * ce;
}

template <int HDim = 32>
inline double eval_hl_gauss_33_mix_loss_grad(const float h[HDim],
                                             float target_y,
                                             float weight,
                                             const float hl_w[33][HDim],
                                             const float hl_b[33],
                                             float out_dlogit[33],
                                             float out_dh[HDim],
                                             float ens_mu,
                                             float ens_sd,
                                             float mix_alpha) noexcept {
    if (mix_alpha <= 0.0f) {
        return eval_hl_gauss_33_loss_grad<HDim>(h, target_y, weight, hl_w, hl_b, out_dlogit, out_dh);
    }
    constexpr int kBins = 33;
    constexpr double kSqrt2 = 1.4142135623730950488;
    constexpr double kInvSig1Rt2 = 1.0 / (3.0 * kSqrt2);
    const double alpha_m = std::clamp(static_cast<double>(mix_alpha), 0.0, 1.0);
    const double sd_d = static_cast<double>(ens_sd);
    const double sig2 = std::clamp(std::sqrt(9.0 + sd_d * sd_d), 3.0, 12.0);
    const double inv_sig2_rt2 = 1.0 / (sig2 * kSqrt2);
    double q1[kBins]{}, q2[kBins]{};
    double q1_sum = 0.0, q2_sum = 0.0;
    for (int b = 0; b < kBins; ++b) {
        const double z = -64.0 + 4.0 * static_cast<double>(b);
        const double c1_hi = 0.5 * std::erfc(-(z + 2.0 - static_cast<double>(target_y)) * kInvSig1Rt2);
        const double c1_lo = 0.5 * std::erfc(-(z - 2.0 - static_cast<double>(target_y)) * kInvSig1Rt2);
        const double v1 = std::max(0.0, c1_hi - c1_lo);
        q1[b] = v1;
        q1_sum += v1;
        const double c2_hi = 0.5 * std::erfc(-(z + 2.0 - static_cast<double>(ens_mu)) * inv_sig2_rt2);
        const double c2_lo = 0.5 * std::erfc(-(z - 2.0 - static_cast<double>(ens_mu)) * inv_sig2_rt2);
        const double v2 = std::max(0.0, c2_hi - c2_lo);
        q2[b] = v2;
        q2_sum += v2;
    }
    const double inv_q1 = (q1_sum > 1e-12) ? (1.0 / q1_sum) : (1.0 / static_cast<double>(kBins));
    const double inv_q2 = (q2_sum > 1e-12) ? (1.0 / q2_sum) : (1.0 / static_cast<double>(kBins));
    double q[kBins]{};
    double logit[kBins]{};
    double max_l = -1e30;
    for (int b = 0; b < kBins; ++b) {
        const double p1 = (q1_sum > 1e-12) ? (q1[b] * inv_q1) : inv_q1;
        const double p2 = (q2_sum > 1e-12) ? (q2[b] * inv_q2) : inv_q2;
        q[b] = (1.0 - alpha_m) * p1 + alpha_m * p2;
        double acc = static_cast<double>(hl_b[b]);
        for (int k = 0; k < HDim; ++k) {
            acc += static_cast<double>(hl_w[b][k]) * static_cast<double>(h[k]);
        }
        logit[b] = acc;
        if (acc > max_l) max_l = acc;
    }
    double p[kBins]{};
    double exp_sum = 0.0;
    for (int b = 0; b < kBins; ++b) {
        const double e = std::exp(logit[b] - max_l);
        p[b] = e;
        exp_sum += e;
    }
    const double inv_es = 1.0 / exp_sum;
    const double log_z  = max_l + std::log(exp_sum);
    double ce = 0.0;
    for (int k = 0; k < HDim; ++k) out_dh[k] = 0.0f;
    for (int b = 0; b < kBins; ++b) {
        const double pb = p[b] * inv_es;
        ce -= q[b] * (logit[b] - log_z);
        const float dl = weight * static_cast<float>(pb - q[b]);
        out_dlogit[b] = dl;
        for (int k = 0; k < HDim; ++k) {
            out_dh[k] += dl * hl_w[b][k];
        }
    }
    return static_cast<double>(weight) * ce;
}

template <int Rank = 16>
inline void eval_fm_loss_and_grads(const float v_sum[Rank],
                                   const float q_sum[Rank],
                                   const float alpha[Rank],
                                   float g_val,
                                   const float* g_hl_S,
                                   const float* g_hl_Q,
                                   float& out_fm,
                                   float out_s_clamped[Rank],
                                   float out_g_alpha[Rank],
                                   float out_g_S[Rank],
                                   float out_g_Q[Rank]) noexcept {
    float fm_acc = 0.0f;
    for (int f = 0; f < Rank; ++f) {
        const float s_raw = v_sum[f];
        const float sc    = std::clamp(s_raw, -16.0f, 16.0f);
        const float d     = sc * sc - q_sum[f];
        out_s_clamped[f]  = sc;
        fm_acc           += alpha[f] * d;
        const bool in_rng = (s_raw > -16.0f && s_raw < 16.0f);
        out_g_alpha[f]    = g_val * 0.5f * d;
        const float gs_fm = in_rng ? (g_val * alpha[f] * sc) : 0.0f;
        const float gs_hl = (g_hl_S != nullptr && in_rng) ? g_hl_S[f] : 0.0f;
        out_g_S[f]        = gs_fm + gs_hl;
        out_g_Q[f]        = -0.5f * g_val * alpha[f] + (g_hl_Q != nullptr ? g_hl_Q[f] : 0.0f);
    }
    out_fm = 0.5f * fm_acc;
}

template <int Rank = 16>
inline void eval_fm_v2_loss_and_grads(const float v_sum[Rank],
                                      const float q_sum[Rank],
                                      const float c_sum[Rank / 2],
                                      const float alpha[Rank],
                                      const float* gamma,
                                      const float* beta,
                                      float g_val,
                                      const float* g_hl_S,
                                      const float* g_hl_Q,
                                      float& out_fm,
                                      float out_s_clamped[Rank],
                                      float out_g_alpha[Rank],
                                      float out_g_gamma[Rank / 2],
                                      float out_g_beta[Rank],
                                      float out_g_S[Rank],
                                      float out_g_Q[Rank],
                                      float out_g_C[Rank / 2]) noexcept {
    constexpr int kHalf = Rank / 2;
    bool in_rng[Rank]{};
    float y_a = 0.0f;
    for (int f = 0; f < Rank; ++f) {
        const float s_raw = v_sum[f];
        const float sc    = std::clamp(s_raw, -16.0f, 16.0f);
        const float d     = sc * sc - q_sum[f];
        out_s_clamped[f]  = sc;
        in_rng[f]         = (s_raw > -16.0f && s_raw < 16.0f);
        y_a              += alpha[f] * d;
        out_g_alpha[f]    = g_val * 0.5f * d;
        const float gs_fm = in_rng[f] ? (g_val * alpha[f] * sc) : 0.0f;
        const float gs_hl = (g_hl_S != nullptr && in_rng[f]) ? g_hl_S[f] : 0.0f;
        out_g_S[f]        = gs_fm + gs_hl;
        out_g_Q[f]        = -0.5f * g_val * alpha[f] + (g_hl_Q != nullptr ? g_hl_Q[f] : 0.0f);
    }
    float y_g = 0.0f;
    if (gamma != nullptr) {
        for (int j = 0; j < kHalf; ++j) {
            const float dc   = out_s_clamped[j] * out_s_clamped[j + kHalf] - c_sum[j];
            y_g             += gamma[j] * dc;
            out_g_gamma[j]   = g_val * dc;
            out_g_C[j]       = -g_val * gamma[j];
            if (in_rng[j])         out_g_S[j]         += g_val * gamma[j] * out_s_clamped[j + kHalf];
            if (in_rng[j + kHalf]) out_g_S[j + kHalf] += g_val * gamma[j] * out_s_clamped[j];
        }
    } else {
        for (int j = 0; j < kHalf; ++j) {
            out_g_gamma[j] = 0.0f;
            out_g_C[j]     = 0.0f;
        }
    }
    float y_b = 0.0f;
    if (beta != nullptr) {
        for (int f = 0; f < Rank; ++f) {
            y_b           += beta[f] * out_s_clamped[f];
            out_g_beta[f]  = g_val * out_s_clamped[f];
            if (in_rng[f]) out_g_S[f] += g_val * beta[f];
        }
    } else {
        for (int f = 0; f < Rank; ++f) {
            out_g_beta[f] = 0.0f;
        }
    }
    out_fm = 0.5f * y_a + y_g + y_b;
}

template <int Rank = 16>
inline void eval_dual_screlu_loss_and_grads(const float v_sum[Rank],
                                            const float w_pos[Rank],
                                            const float w_neg[Rank],
                                            float g_val,
                                            const float* g_aux_S,
                                            float& out_ds,
                                            float out_s_clamped[Rank],
                                            float out_g_wpos[Rank],
                                            float out_g_wneg[Rank],
                                            float out_g_S[Rank]) noexcept {
    float acc = 0.0f;
    for (int f = 0; f < Rank; ++f) {
        const float s_raw = v_sum[f];
        const float sc    = std::clamp(s_raw, -16.0f, 16.0f);
        out_s_clamped[f]  = sc;
        const float p     = (sc > 0.0f) ? sc : 0.0f;
        const float n     = (sc < 0.0f) ? (-sc) : 0.0f;
        acc              += w_pos[f] * (p * p) + w_neg[f] * (n * n);
        out_g_wpos[f]     = g_val * 0.5f * (p * p);
        out_g_wneg[f]     = g_val * 0.5f * (n * n);
        float gs = 0.0f;
        if (s_raw > 0.0f && s_raw < 16.0f) {
            gs = g_val * w_pos[f] * sc;
        } else if (s_raw < 0.0f && s_raw > -16.0f) {
            gs = g_val * w_neg[f] * sc;
        }
        if (g_aux_S != nullptr && s_raw > -16.0f && s_raw < 16.0f) {
            gs += g_aux_S[f];
        }
        out_g_S[f] = gs;
    }
    out_ds = 0.5f * acc;
}

inline void eval_dual_screlu_l2_loss_and_grads(const float v_sum[32],
                                               const float w1[16][64],
                                               const float b1[16],
                                               const float w2[16],
                                               float g_val,
                                               float& out_l2,
                                               float out_g_w1[16][64],
                                               float out_g_b1[16],
                                               float out_g_w2[16],
                                               float out_g_S_add[32]) noexcept {
    float sc[32];
    float u[64];
    for (int f = 0; f < 32; ++f) {
        const float s_c = std::clamp(v_sum[f], -16.0f, 16.0f);
        sc[f] = s_c;
        const float p = (s_c > 0.0f) ? s_c : 0.0f;
        const float n = (s_c < 0.0f) ? (-s_c) : 0.0f;
        u[f]      = (p * p) * (1.0f / 256.0f);
        u[32 + f] = (n * n) * (1.0f / 256.0f);
    }
    float g_u[64]{};
    float acc_l2 = 0.0f;
    for (int j = 0; j < 16; ++j) {
        float z2 = b1[j];
        for (int i = 0; i < 64; ++i) z2 += w1[j][i] * u[i];
        const float c2 = std::clamp(z2, 0.0f, 4.0f);
        const float a2 = c2 * c2;
        acc_l2 += w2[j] * a2;
        out_g_w2[j] = g_val * a2;
        const float g_z2 = (z2 > 0.0f && z2 < 4.0f) ? (g_val * 2.0f * w2[j] * c2) : 0.0f;
        out_g_b1[j] = g_z2;
        for (int i = 0; i < 64; ++i) {
            out_g_w1[j][i] = g_z2 * u[i];
            g_u[i] += w1[j][i] * g_z2;
        }
    }
    out_l2 = acc_l2;
    for (int f = 0; f < 32; ++f) {
        const float s_raw = v_sum[f];
        float gs = 0.0f;
        if (s_raw > 0.0f && s_raw < 16.0f) {
            gs = g_u[f] * (sc[f] * (1.0f / 128.0f));
        } else if (s_raw < 0.0f && s_raw > -16.0f) {
            gs = g_u[32 + f] * (sc[f] * (1.0f / 128.0f));
        }
        out_g_S_add[f] = gs;
    }
}

// Phase E31: D4-equivariant Dual Ownership Auxiliary Head (Global 10-orbit + Local 16-inst/64-orbit)
static constexpr int kOwnGlobalOrbits = 10;
static constexpr uint64_t kOwnGlobalOrbitMasks[kOwnGlobalOrbits] = {
    0x8100000000000081ULL, 0x4281000000008142ULL, 0x2400810000810024ULL,
    0x1800008181000018ULL, 0x0042000000004200ULL, 0x0024420000422400ULL,
    0x0018004242001800ULL, 0x0000240000240000ULL, 0x0000182424180000ULL,
    0x0000001818000000ULL
};
static constexpr float kOwnGlobalOrbitWeights[kOwnGlobalOrbits] = {
    4.0f/64.0f, 8.0f/64.0f, 8.0f/64.0f, 8.0f/64.0f, 4.0f/64.0f,
    8.0f/64.0f, 8.0f/64.0f, 4.0f/64.0f, 8.0f/64.0f, 4.0f/64.0f
};
static constexpr float kOwnGlobalOrbitInvCnt[kOwnGlobalOrbits] = {
    1.0f/4.0f, 1.0f/8.0f, 1.0f/8.0f, 1.0f/8.0f, 1.0f/4.0f,
    1.0f/8.0f, 1.0f/8.0f, 1.0f/4.0f, 1.0f/8.0f, 1.0f/4.0f
};
static constexpr int kOwnLocalNumOrbs[5] = {4, 5, 4, 4, 2};

struct OwnLocalTable {
    struct Inst {
        uint8_t  ft = 0u;
        uint8_t  num_orbs = 0u;
        uint64_t orb_mask[5]{};
        float    inv_cnt[5]{};
    };
    Inst inst[16]{};
};

inline const OwnLocalTable& own_local_table() noexcept {
    static const OwnLocalTable lt = []() {
        OwnLocalTable t{};
        // Explicitly use P2CoreV3Eval::tables() so V1/V2 trainer instantiations compile cleanly.
        const auto& v3t = p2c::eval::P2CoreV3Eval::tables();
        static constexpr int kPatIds[16] = {
            0, 1, 2, 3,
            12, 13, 14, 15,
            32, 33, 34, 35,
            44, 45,
            46, 47
        };
        static constexpr uint8_t kFtIds[16] = {
            0, 0, 0, 0,
            1, 1, 1, 1,
            2, 2, 2, 2,
            3, 3,
            4, 4
        };
        for (int k = 0; k < 16; ++k) {
            const auto& pd = v3t.pats[static_cast<size_t>(kPatIds[k])];
            const uint8_t ft = kFtIds[k];
            auto& dst = t.inst[k];
            dst.ft = ft;
            dst.num_orbs = static_cast<uint8_t>(kOwnLocalNumOrbs[ft]);
            auto add_orb = [&](int oid, std::initializer_list<int> idxs) {
                uint64_t m = 0ULL;
                for (int ci : idxs) m |= (1ULL << pd.cells[ci]);
                dst.orb_mask[oid] = m;
                dst.inv_cnt[oid] = 1.0f / static_cast<float>(bb::popcount(m));
            };
            if (ft == 1u) {
                add_orb(0, {0});
                add_orb(1, {1, 3});
                add_orb(2, {2, 6});
                add_orb(3, {4});
                add_orb(4, {5, 7});
            } else if (ft == 4u) {
                add_orb(0, {0, 1, 6, 7});
                add_orb(1, {2, 3, 4, 5});
            } else {
                add_orb(0, {0, 7});
                add_orb(1, {1, 6});
                add_orb(2, {2, 5});
                add_orb(3, {3, 4});
            }
        }
        return t;
    }();
    return lt;
}

template <int Rank>
struct OwnAuxGradAcc {
    double d_gw[kOwnGlobalOrbits][2 * Rank]{};
    double d_gb[kOwnGlobalOrbits]{};
    double d_lw[5][5][2 * Rank]{};
    double d_lb[5][5]{};
    bool   any = false;

    void clear() noexcept {
        if (!any) return;
        for (int o = 0; o < kOwnGlobalOrbits; ++o) {
            d_gb[o] = 0.0;
            for (int m = 0; m < 2 * Rank; ++m) d_gw[o][m] = 0.0;
        }
        for (int ft = 0; ft < 5; ++ft) {
            for (int o = 0; o < 5; ++o) {
                d_lb[ft][o] = 0.0;
                for (int m = 0; m < 2 * Rank; ++m) d_lw[ft][o][m] = 0.0;
            }
        }
        any = false;
    }
};

template <int Rank>
inline double eval_fm_ownership_aux_loss_grad(const float s_clamped[Rank],
                                              const float q_sum[Rank],
                                              const float* v_inst[16],
                                              const Ownership16& own,
                                              float weight,
                                              const OwnLocalTable& ltbl,
                                              const float own_gw[kOwnGlobalOrbits][2 * Rank],
                                              const float own_gb[kOwnGlobalOrbits],
                                              const float own_lw[5][5][2 * Rank],
                                              const float own_lb[5][5],
                                              OwnAuxGradAcc<Rank>& acc,
                                              float out_own_S[Rank],
                                              float out_own_Q[Rank],
                                              float out_own_gv[16][Rank]) noexcept {
    constexpr int kHDim = 2 * Rank;
    for (int f = 0; f < Rank; ++f) {
        out_own_S[f] = 0.0f;
        out_own_Q[f] = 0.0f;
    }
    for (int k = 0; k < 16; ++k) {
        for (int f = 0; f < Rank; ++f) out_own_gv[k][f] = 0.0f;
    }

    const bool do_grad = (weight > 0.0f);
    // Global 10-Orbit head
    float h_g[kHDim];
    bool d_in_rng[Rank];
    for (int f = 0; f < Rank; ++f) {
        h_g[f] = s_clamped[f];
        const float raw_d = 0.5f * (s_clamped[f] * s_clamped[f] - q_sum[f]);
        d_in_rng[f] = (raw_d > -32.0f && raw_d < 32.0f);
        h_g[Rank + f] = std::clamp(raw_d, -32.0f, 32.0f);
    }
    const float w_g = 0.5f * weight;
    float dh_g[kHDim]{};
    double g_mae = 0.0;
    for (int o = 0; o < kOwnGlobalOrbits; ++o) {
        const uint64_t mask = kOwnGlobalOrbitMasks[o];
        const float y = static_cast<float>(bb::popcount(own.final_P & mask) - bb::popcount(own.final_O & mask))
                      * kOwnGlobalOrbitInvCnt[o];
        float z = own_gb[o];
        for (int m = 0; m < kHDim; ++m) z += own_gw[o][m] * h_g[m];
        const float p = std::tanh(z);
        g_mae += static_cast<double>(kOwnGlobalOrbitWeights[o]) * std::abs(static_cast<double>(p - y));
        if (do_grad) {
            const float dl = w_g * kOwnGlobalOrbitWeights[o] * (p - y) * (1.0f - p * p);
            acc.d_gb[o] += static_cast<double>(dl);
            for (int m = 0; m < kHDim; ++m) {
                acc.d_gw[o][m] += static_cast<double>(dl * h_g[m]);
                dh_g[m] += dl * own_gw[o][m];
            }
        }
    }
    if (do_grad) {
        acc.any = true;
        for (int f = 0; f < Rank; ++f) {
            out_own_S[f] += dh_g[f] + (d_in_rng[f] ? (dh_g[Rank + f] * s_clamped[f]) : 0.0f);
            out_own_Q[f] += d_in_rng[f] ? (-0.5f * dh_g[Rank + f]) : 0.0f;
        }
    }

    // Local 16-Instance (64 total spatial orbits) head
    const float w_l = 0.5f * weight * (1.0f / 64.0f);
    double l_mae_sum = 0.0;
    for (int k = 0; k < 16; ++k) {
        const auto& ins = ltbl.inst[k];
        const int ft = static_cast<int>(ins.ft);
        const int no = static_cast<int>(ins.num_orbs);
        const float* vk = v_inst[k];
        float h_k[kHDim];
        for (int f = 0; f < Rank; ++f) {
            h_k[f]        = vk[f];
            h_k[Rank + f] = s_clamped[f];
        }
        float dh_k[kHDim]{};
        for (int o = 0; o < no; ++o) {
            const uint64_t mask = ins.orb_mask[o];
            const float y = static_cast<float>(bb::popcount(own.final_P & mask) - bb::popcount(own.final_O & mask))
                          * ins.inv_cnt[o];
            float z = own_lb[ft][o];
            for (int m = 0; m < kHDim; ++m) z += own_lw[ft][o][m] * h_k[m];
            const float p = std::tanh(z);
            l_mae_sum += std::abs(static_cast<double>(p - y));
            if (do_grad) {
                const float dl = w_l * (p - y) * (1.0f - p * p);
                acc.d_lb[ft][o] += static_cast<double>(dl);
                for (int m = 0; m < kHDim; ++m) {
                    acc.d_lw[ft][o][m] += static_cast<double>(dl * h_k[m]);
                    dh_k[m] += dl * own_lw[ft][o][m];
                }
            }
        }
        if (do_grad) {
            for (int f = 0; f < Rank; ++f) {
                out_own_gv[k][f] += dh_k[f];
                out_own_S[f]     += dh_k[Rank + f];
            }
        }
    }
    return 0.5 * g_mae + 0.5 * (l_mae_sum * (1.0 / 64.0));
}

struct EvalJitterPos {
    uint64_t P = 0ULL;
    uint64_t O = 0ULL;
    int      ply = 0;
};

struct EvalJitterStats {
    double   mean_all     = 0.0;
    double   mean_eg19_26 = 0.0;
    uint64_t count_all    = 0u;
    uint64_t count_eg     = 0u;
};

template <typename EvalT>
inline EvalJitterStats compute_eval_jitter_1ply(const EvalT& ev,
                                                const std::vector<EvalJitterPos>& positions) noexcept {
    EvalJitterStats st{};
    double sum_all = 0.0;
    double sum_eg  = 0.0;
    const double inv_unit = 1.0 / static_cast<double>(p2c::SCORE_UNIT);
    for (const auto& pos : positions) {
        uint64_t moves = p2c::bb::get_moves(pos.P, pos.O);
        if (moves == 0ULL) continue;
        const double v0 = static_cast<double>(ev.evaluate_stateless(pos.P, pos.O, pos.ply).score) * inv_unit;
        const int cply = std::min(pos.ply + 1, 59);
        double v1 = -1e9;
        while (moves) {
            const int sq = p2c::bb::ctz(moves);
            moves &= (moves - 1ULL);
            const uint64_t fl = p2c::bb::calc_flip_unchecked(pos.P, pos.O, sq);
            const uint64_t cP = pos.O ^ fl;
            const uint64_t cO = pos.P ^ fl ^ (1ULL << sq);
            double child_v = 0.0;
            if (cP == 0ULL) {
                child_v = -64.0;
            } else if (p2c::bb::get_moves(cP, cO) == 0ULL) {
                if (p2c::bb::get_moves(cO, cP) == 0ULL) {
                    child_v = static_cast<double>(p2c::final_disc_diff(cP, cO));
                } else {
                    child_v = -static_cast<double>(ev.evaluate_stateless(cO, cP, cply).score) * inv_unit;
                }
            } else {
                child_v = static_cast<double>(ev.evaluate_stateless(cP, cO, cply).score) * inv_unit;
            }
            const double sc = -child_v;
            if (sc > v1) v1 = sc;
        }
        const double jit = std::abs(v1 - v0);
        sum_all += jit;
        ++st.count_all;
        if (pos.ply >= 34 && pos.ply <= 41) {
            sum_eg += jit;
            ++st.count_eg;
        }
    }
    if (st.count_all > 0u) st.mean_all = sum_all / static_cast<double>(st.count_all);
    if (st.count_eg  > 0u) st.mean_eg19_26 = sum_eg / static_cast<double>(st.count_eg);
    return st;
}

} // namespace detail

// =============================================================================
// P2CoreTrainer (Step 4):
//   - P2-HPF Hierarchical Residual Parameterization (parent 7/8-cell sub-tuples
//     merged into 9/10-cell child tables at quantization -> 0 inference overhead)
//   - Sparse Mini-Batch AdamW with cosine LR decay
//   - PairRank logistic loss on Sample32 pairs (even/odd slots with matching salt)
//   - Midgame rebalancing + same-parity adjacent stage smoothing + unit-slope recal
//   - Zero-init residual L1 8->4->1 SCReLU head + OOF split uint8_t sigma
// =============================================================================
template <typename EvalT = p2c::eval::P2CoreEval>
class P2CoreTrainerT {
public:
    static constexpr int  kNumStages     = EvalT::kNumStages;
    static constexpr int  kNumTypes      = EvalT::kNumTypes;
    static constexpr int  kNumPatterns   = EvalT::kNumPatterns;
    static constexpr int  kNumGroups     = EvalT::kNumGroups;
    static constexpr int  kGroupSize     = EvalT::kGroupSize;
    static constexpr int  kNlHidden      = EvalT::kNlHidden;
    static constexpr int  kTotalStates   = EvalT::kTotalStates;
    static constexpr int  kVarStates     = EvalT::kVarStates;
    static constexpr int  kVarInsts      = EvalT::kVarInsts;
    static constexpr bool kHasSurplus        = EvalT::kHasSurplus;
    static constexpr bool kHasGlobalFeats    = EvalT::kHasGlobalFeats;
    static constexpr bool kHasQuadBilinear   = EvalT::kHasQuadBilinear;
    static constexpr int  kSurplusStates     = EvalT::kSurplusStates;
    static constexpr int  kParityStates      = EvalT::kParityStates;
    static constexpr int  kPotMobStates      = EvalT::kPotMobStates;
    static constexpr int  kEdgeStabStates    = EvalT::kEdgeStabStates;
    static constexpr int  kGlobalExtraStates = kParityStates + kPotMobStates + kEdgeStabStates; // 114
    static constexpr int  kQuadBilinearDim   = EvalT::kQuadBilinearDim;
    static constexpr std::array<uint8_t, kParityStates> kParityCanon = {
        0, 1, 1, 3, 1, 5, 3, 7, 1, 3, 5, 7, 3, 7, 7, 15
    };
    static constexpr int  kNumCoarse     = 6;

    explicit P2CoreTrainerT(uint64_t seed = 0xC0DE6401ULL) : rng_(seed) {}

    // Phase E15-B: Tapered De-Shrunk Empirical Bayes fusion
    static inline float tapered_deshrunk_eb(float w_folded, float p_prior, float w_mlp,
                                            uint32_t n, float lc, bool is_large, float kappa) noexcept {
        if (n > 32u || !is_large || kappa <= 0.0f) {
            return w_folded;
        }
        if (n == 0u) {
            return std::clamp(w_mlp, -31.5f, 31.5f);
        }
        const float nf = static_cast<float>(n);
        const float w_deshrunk = ((nf + lc) * w_folded - lc * p_prior + kappa * w_mlp) / (nf + kappa);
        const float taper = (n <= 10u) ? 1.0f : std::clamp(1.0f - static_cast<float>(n - 10u) / 22.0f, 0.0f, 1.0f);
        return (1.0f - taper) * w_folded + taper * std::clamp(w_deshrunk, -31.5f, 31.5f);
    }

    // E19-A: Target-Calibrated Bounded PairRank (strictly C1 convex asymmetric Huber)
    static inline void eval_bounded_pair_loss(float margin, float dy_target, float pw,
                                              float delta, float over_eps,
                                              float& out_loss, float& out_g, float& out_h) noexcept {
        const float d = std::max(0.25f, delta);
        const float diff = margin - dy_target;
        if (diff < 0.0f) {
            const float a = -diff;
            if (a <= d) {
                out_loss = 0.5f * pw * a * a;
                out_g    = pw * diff;
                out_h    = pw;
            } else {
                out_loss = pw * d * (a - 0.5f * d);
                out_g    = -pw * d;
                out_h    = pw * (d / a);
            }
        } else {
            const float w2 = std::max(0.0f, over_eps) * pw;
            if (w2 <= 0.0f) {
                out_loss = 0.0f;
                out_g    = 0.0f;
                out_h    = 1.0e-4f * pw;
            } else if (diff <= d) {
                out_loss = 0.5f * w2 * diff * diff;
                out_g    = w2 * diff;
                out_h    = std::max(w2, 1.0e-4f * pw);
            } else {
                out_loss = w2 * d * (diff - 0.5f * d);
                out_g    = w2 * d;
                out_h    = std::max(w2 * (d / diff), 1.0e-4f * pw);
            }
        }
    }

    // E15-A / E19-A: Continuous w_fin target blend & boosted endgame weight for P2Core
    static inline double compute_p2core_sample_weight_and_target(const Sample32& s, double& out_target,
                                                                 bool continuous_w_fin = true) noexcept {
        const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
        const int st  = EvalT::stage_for_ply(ply);
        const auto bs = EoFmTrainer::band_schedule(st >> 1);

        double w_ply = bs.w_ply;
        if (ply >= 42 && ply <= 53) {
            w_ply = 1.45;
        } else if (ply >= 54) {
            w_ply = 1.25;
        }

        const bool is_exact = ((s.flags & S32_ENDGAME_EXACT) != 0u) || (s.depth_eff >= 64u);
        double w_q = 0.90;
        if (is_exact) {
            w_q = 1.50;
        } else if (s.depth_eff >= 10u) {
            w_q = 1.20;
        } else if (s.depth_eff <= 6u) {
            if (ply < 24)                    w_q = 0.80;
            else if (ply >= 30 && ply <= 40) w_q = 0.40;
            else                             w_q = 0.55;
        }
        if ((s.flags & (S32_IS_FORK | S32_PAIR_SECOND)) != 0u) {
            w_q *= 1.15;
        }

        const double td_d   = q8_to_discs(s.td_anchor_q8);
        const double leaf_d = q8_to_discs(s.leaf_val_q8);
        if (is_exact) {
            out_target = td_d;
        } else if ((s.flags & (S32_IS_LEAF_RESEARCH | S32_OFFPOLICY_TRUNC)) != 0u) {
            out_target = leaf_d;
        } else if (continuous_w_fin) {
            if (ply < 8) {
                out_target = leaf_d;
            } else if (ply < 24) {
                const double w_fin = 0.20 * (static_cast<double>(ply) / 24.0);
                out_target = w_fin * td_d + (1.0 - w_fin) * leaf_d;
            } else if (ply <= 39) {
                const double w_fin = 0.20 + 0.80 * std::pow(static_cast<double>(ply - 24) / 16.0, 1.35);
                out_target = w_fin * td_d + (1.0 - w_fin) * leaf_d;
            } else {
                out_target = td_d;
            }
        } else {
            if (ply < 24) {
                out_target = leaf_d;
            } else if (ply <= 41) {
                const double k0 = 4.0 * (10.0 / std::max(6.0, static_cast<double>(s.depth_eff)));
                const double w_fin = 1.0 / (1.0 + std::pow(static_cast<double>(42 - ply) / k0, 1.25));
                out_target = w_fin * td_d + (1.0 - w_fin) * leaf_d;
            } else {
                out_target = td_d;
            }
        }

        return (static_cast<double>(s.weight_q8) / 256.0) * w_ply * w_q;
    }

    // D4-symmetric 8-cell parent projection indices for every num_cells >= 9 pattern type
    static inline std::array<int, 8> parent_keep_pos(int tid) noexcept {
        if constexpr (EvalT::kPatternVer == 4) {
            if (tid == 2) return {0, 1, 2, 3, 5, 6, 7, 8};          // Corner2x5 -> Corner2x4
            if (tid == 3 || tid == 9) return {0, 1, 2, 4, 5, 6, 7, 8}; // Corner10_tri / Diag7+2Cnr
            return {0, 1, 2, 3, 4, 5, 6, 7};                        // Edge+2X, Corner3x3+Diag, Line2+2C
        } else {
            if (tid == 4 || (EvalT::kPatternVer >= 2 && tid == 15)) {
                return {0, 1, 2, 3, 5, 6, 7, 8}; // Corner2x4 & MidBlock2x4
            }
            if (tid == 5 || (EvalT::kPatternVer >= 3 && tid == 12)) {
                return {0, 1, 2, 4, 5, 6, 7, 8}; // Corner8_no22 / Diag7_8
            }
            if (EvalT::kPatternVer >= 3 && tid == 6) {
                return {1, 2, 3, 4, 5, 6, 7, 8}; // Inner8_no33 from Inner3x3+Corner
            }
            return {0, 1, 2, 3, 4, 5, 6, 7}; // Edge8, CornerCross8/Corner8_no22, Line2/3/4, Diag8
        }
    }

    static inline uint8_t d4_sq_local(uint8_t sq, int sym) noexcept {
        int r = sq >> 3, col = sq & 7;
        if (sym & 1) col = 7 - col;
        if (sym & 2) r   = 7 - r;
        if (sym & 4) std::swap(r, col);
        return static_cast<uint8_t>((r << 3) | col);
    }

    // E15-A: D4-canonical shared 8-cell parent hierarchy map (works for both v1 and v2)
    struct HierParentMap {
        static constexpr uint16_t kNoParent = 0xFFFFu;

        struct ActiveParentPat {
            uint8_t  src_pat_idx;
            uint8_t  parent_type_id;
            uint32_t p_canon_off;
        };

        uint32_t C_c = 0u; // total child canonical states
        uint32_t C_p = 0u; // total shared 8c parent canonical states
        int      num_parent_types = 0;

        std::vector<uint32_t> raw_to_canon;          // [kTotalStates] -> [0..C_c)
        std::vector<uint16_t> raw_to_local_canon;    // [kTotalStates] -> local canon within type
        std::array<uint32_t, kNumTypes>    type_canon_off{};
        std::array<uint32_t, kNumPatterns> pat_canon_off{};
        std::vector<uint8_t>  canon_is_large;        // [C_c] 1 iff num_cells >= 9

        std::vector<uint16_t> child_to_parent;       // [C_c] -> [0..C_p) or kNoParent
        std::vector<uint8_t>  parent_share_deg;      // [C_p] share degree K in {1,2,3}
        std::vector<float>    parent_inv_share;      // [C_p] 1.0f / K
        std::vector<uint32_t> p_child_off;           // [C_p + 1] CSR offsets
        std::vector<uint32_t> p_child_ids;           // [sum_deg] child canon IDs per parent
        std::vector<ActiveParentPat> active_parent_pats; // v2: 28 inst, v1: 20 inst
    };

    static inline HierParentMap build_hier_parent_map() {
        const auto& tbl = EvalT::tables();
        std::array<uint32_t, 11> pow3_arr{};
        pow3_arr[0] = 1u;
        for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;

        HierParentMap hm{};
        hm.raw_to_canon.assign(kTotalStates, 0u);
        hm.raw_to_local_canon.assign(kTotalStates, 0u);
        hm.canon_is_large.reserve(270000u);

        // 1. Build child canonical IDs (identical to Flat PCG)
        uint32_t num_canon = 0u;
        for (int tid = 0; tid < kNumTypes; ++tid) {
            const auto& ts = tbl.types[static_cast<size_t>(tid)];
            const int k = ts.num_cells;
            const uint32_t sc = ts.state_count;
            const uint8_t is_large = (k >= 9) ? 1u : 0u;
            hm.type_canon_off[static_cast<size_t>(tid)] = num_canon;

            std::vector<uint8_t> digits(static_cast<size_t>(k), 0u);
            auto min_orbit = [&](uint32_t s) noexcept -> uint32_t {
                uint32_t tmp = s;
                for (int i = 0; i < k; ++i) {
                    digits[static_cast<size_t>(i)] = static_cast<uint8_t>(tmp % 3u);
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

            constexpr uint32_t kUnassigned = 0xFFFFFFFFu;
            std::vector<uint32_t> rep_to_local(sc, kUnassigned);
            uint32_t local_cnt = 0u;
            for (uint32_t s = 0u; s < sc; ++s) {
                const uint32_t cp = min_orbit(s);
                if (rep_to_local[cp] == kUnassigned) {
                    rep_to_local[cp] = local_cnt++;
                    hm.canon_is_large.push_back(is_large);
                }
                const uint32_t lid = rep_to_local[cp];
                hm.raw_to_local_canon[ts.w_offset + s] = static_cast<uint16_t>(lid);
                hm.raw_to_canon[ts.w_offset + s]       = num_canon + lid;
            }
            num_canon += local_cnt;
        }
        hm.C_c = num_canon;
        for (int p = 0; p < kNumPatterns; ++p) {
            hm.pat_canon_off[static_cast<size_t>(p)] = hm.type_canon_off[tbl.pats[static_cast<size_t>(p)].type_id];
        }

        // 2. Discover unique D4-canonical shared 8-cell parent types
        struct ParentTypeRec {
            std::array<uint8_t, 8> base_cells{};
            uint8_t  share_deg   = 0u;
            uint8_t  first_tid   = 0u;
            uint32_t p_canon_off = 0u;
            uint32_t p_canon_cnt = 0u;
            std::array<uint16_t, 6561> raw_to_local_pcanon{};
        };
        std::vector<ParentTypeRec> ptypes;
        std::array<int, kNumTypes> type_to_ptid{};
        type_to_ptid.fill(-1);

        uint32_t cur_cp = 0u;
        for (int tid = 0; tid < kNumTypes; ++tid) {
            const auto& ts = tbl.types[static_cast<size_t>(tid)];
            if (ts.num_cells < 9) continue;

            // Find first pattern instance of this tid (the base sym=0 instance)
            int base_pat = -1;
            for (int p = 0; p < kNumPatterns; ++p) {
                if (tbl.pats[static_cast<size_t>(p)].type_id == tid) {
                    base_pat = p;
                    break;
                }
            }
            const auto keep = parent_keep_pos(tid);
            std::array<uint8_t, 8> pcells{};
            for (int i = 0; i < 8; ++i) {
                pcells[static_cast<size_t>(i)] = tbl.pats[static_cast<size_t>(base_pat)].cells[keep[static_cast<size_t>(i)]];
            }

            int found = -1;
            for (int pt = 0; pt < static_cast<int>(ptypes.size()); ++pt) {
                if (ptypes[static_cast<size_t>(pt)].base_cells == pcells) {
                    found = pt;
                    break;
                }
            }
            if (found >= 0) {
                ptypes[static_cast<size_t>(found)].share_deg++;
                type_to_ptid[static_cast<size_t>(tid)] = found;
                continue;
            }

            ParentTypeRec rec{};
            rec.base_cells  = pcells;
            rec.share_deg   = 1u;
            rec.first_tid   = static_cast<uint8_t>(tid);
            rec.p_canon_off = cur_cp;

            uint64_t base_mask = 0ULL;
            for (int i = 0; i < 8; ++i) base_mask |= (1ULL << pcells[static_cast<size_t>(i)]);
            uint8_t stab_perms[8][8]{};
            int num_stab = 0;
            for (int sym = 0; sym < 8; ++sym) {
                uint64_t m = 0ULL;
                uint8_t tr[8]{};
                for (int i = 0; i < 8; ++i) {
                    tr[i] = d4_sq_local(pcells[static_cast<size_t>(i)], sym);
                    m |= (1ULL << tr[i]);
                }
                if (m == base_mask) {
                    for (int i = 0; i < 8; ++i) {
                        for (int j = 0; j < 8; ++j) {
                            if (tr[i] == pcells[static_cast<size_t>(j)]) {
                                stab_perms[num_stab][i] = static_cast<uint8_t>(j);
                                break;
                            }
                        }
                    }
                    ++num_stab;
                }
            }

            constexpr uint32_t kUnassigned = 0xFFFFFFFFu;
            std::array<uint32_t, 6561> rep_to_local{};
            rep_to_local.fill(kUnassigned);
            uint32_t lcnt = 0u;
            uint8_t dig[8]{};
            for (uint32_t s = 0u; s < 6561u; ++s) {
                uint32_t tmp = s;
                for (int i = 0; i < 8; ++i) { dig[i] = static_cast<uint8_t>(tmp % 3u); tmp /= 3u; }
                uint32_t canon = s;
                for (int si = 1; si < num_stab; ++si) {
                    uint32_t ps = 0u;
                    for (int i = 0; i < 8; ++i) ps += static_cast<uint32_t>(dig[stab_perms[si][i]]) * pow3_arr[i];
                    if (ps < canon) canon = ps;
                }
                if (rep_to_local[canon] == kUnassigned) {
                    rep_to_local[canon] = lcnt++;
                }
                rec.raw_to_local_pcanon[s] = static_cast<uint16_t>(rep_to_local[canon]);
            }
            rec.p_canon_cnt = lcnt;
            cur_cp += lcnt;

            const int pt_id = static_cast<int>(ptypes.size());
            type_to_ptid[static_cast<size_t>(tid)] = pt_id;
            ptypes.push_back(rec);
        }

        hm.C_p = cur_cp;
        hm.num_parent_types = static_cast<int>(ptypes.size());
        hm.parent_share_deg.assign(hm.C_p, 1u);
        hm.parent_inv_share.assign(hm.C_p, 1.0f);
        for (int pt = 0; pt < hm.num_parent_types; ++pt) {
            const auto& rec = ptypes[static_cast<size_t>(pt)];
            const float inv_k = 1.0f / static_cast<float>(rec.share_deg);
            for (uint32_t j = 0u; j < rec.p_canon_cnt; ++j) {
                hm.parent_share_deg[rec.p_canon_off + j] = rec.share_deg;
                hm.parent_inv_share[rec.p_canon_off + j] = inv_k;
            }
            for (int p = 0; p < kNumPatterns; ++p) {
                if (tbl.pats[static_cast<size_t>(p)].type_id == rec.first_tid) {
                    hm.active_parent_pats.push_back(typename HierParentMap::ActiveParentPat{
                        static_cast<uint8_t>(p), static_cast<uint8_t>(pt), rec.p_canon_off
                    });
                }
            }
        }

        // 3. Map every child canonical ID -> shared parent canonical ID + CSR parent->children
        hm.child_to_parent.assign(hm.C_c, HierParentMap::kNoParent);
        for (int tid = 0; tid < kNumTypes; ++tid) {
            const int pt = type_to_ptid[static_cast<size_t>(tid)];
            if (pt < 0) continue;
            const auto& ts  = tbl.types[static_cast<size_t>(tid)];
            const auto& rec = ptypes[static_cast<size_t>(pt)];
            const auto keep = parent_keep_pos(tid);
            uint8_t digs[10]{};
            for (uint32_t s = 0u; s < ts.state_count; ++s) {
                const uint32_t cid = hm.raw_to_canon[ts.w_offset + s];
                if (hm.child_to_parent[cid] != HierParentMap::kNoParent) continue;
                uint32_t tmp = s;
                for (int i = 0; i < ts.num_cells; ++i) { digs[i] = static_cast<uint8_t>(tmp % 3u); tmp /= 3u; }
                uint32_t ps = 0u;
                for (int i = 0; i < 8; ++i) ps += static_cast<uint32_t>(digs[keep[static_cast<size_t>(i)]]) * pow3_arr[i];
                const uint32_t pid = rec.p_canon_off + rec.raw_to_local_pcanon[ps];
                hm.child_to_parent[cid] = static_cast<uint16_t>(pid);
            }
        }

        hm.p_child_off.assign(hm.C_p + 1u, 0u);
        for (uint32_t c = 0u; c < hm.C_c; ++c) {
            const uint16_t pid = hm.child_to_parent[c];
            if (pid != HierParentMap::kNoParent) {
                hm.p_child_off[static_cast<size_t>(pid) + 1u]++;
            }
        }
        for (uint32_t p = 0u; p < hm.C_p; ++p) {
            hm.p_child_off[static_cast<size_t>(p) + 1u] += hm.p_child_off[static_cast<size_t>(p)];
        }
        hm.p_child_ids.assign(hm.p_child_off[hm.C_p], 0u);
        std::vector<uint32_t> cur = hm.p_child_off;
        for (uint32_t c = 0u; c < hm.C_c; ++c) {
            const uint16_t pid = hm.child_to_parent[c];
            if (pid != HierParentMap::kNoParent) {
                hm.p_child_ids[cur[pid]++] = c;
            }
        }
        return hm;
    }

    // E15-A / E19-A: Strictly SPD Congruence Preconditioner
    //   M^{-1} = Q^T block_diag(T_p^{-1}, T_c^{-1}) Q,  Q = [[I, -B^T D_c^{-1}], [0, I]]
    //   + diagonal SPD preconditioner on Coarse-6 / Global-1 blocks (when total_blocks > n_stages)
    struct HierPrecond {
        int    n_stages         = 0;
        int    total_blocks     = 0;
        size_t C_p              = 0u;
        size_t C_c              = 0u;
        size_t stride           = 0u;
        float  le_p             = 0.0f;
        bool   use_thomas       = false;
        bool   use_child_thomas = false;

        std::vector<float> diag_inv;      // [total_blocks * stride]
        std::vector<float> b_pc;          // [n_stages * C_c] Star-Schur coupling b_{s,p,c}
        std::vector<float> thomas_inv_d;  // [n_stages * C_p] stage-major TDMA inverse pivots
        std::vector<float> thomas_inv_dc; // [n_stages * C_c] stage-major TDMA inverse pivots
        std::vector<float> le_c_vec;      // [C_c] per-child even-smoothing coefficient

        static inline float gamma_for_share(uint8_t k) noexcept {
            if (k <= 1u) return 0.85f;
            if (k == 2u) return 0.60f;
            return 0.48f;
        }

        void init(int ns, size_t cp, size_t cc, size_t str, float lameven_p,
                  int tot_blks = -1, bool enable_child_thomas = false,
                  const std::vector<float>* lameven_c = nullptr) {
            n_stages         = ns;
            total_blocks     = (tot_blks >= ns) ? tot_blks : ns;
            C_p              = cp;
            C_c              = cc;
            stride           = str;
            le_p             = lameven_p;
            use_thomas       = (C_p > 0u && n_stages >= 4 && le_p > 0.0f);
            use_child_thomas = (enable_child_thomas && C_c > 0u && n_stages >= 4 && lameven_c != nullptr && lameven_c->size() == C_c);
            diag_inv.assign(static_cast<size_t>(total_blocks) * stride, 1.0f);
            if (C_p > 0u) {
                b_pc.assign(static_cast<size_t>(n_stages) * C_c, 0.0f);
                if (use_thomas) {
                    thomas_inv_d.assign(C_p * static_cast<size_t>(n_stages), 1.0f);
                } else {
                    thomas_inv_d.clear();
                }
            } else {
                b_pc.clear();
                thomas_inv_d.clear();
            }
            if (use_child_thomas) {
                le_c_vec = *lameven_c;
                thomas_inv_dc.assign(C_c * static_cast<size_t>(n_stages), 1.0f);
            } else {
                le_c_vec.clear();
                thomas_inv_dc.clear();
            }
        }

        // Factorize M^{-1} given full Hessian diagonal `diag_full` [total_blocks * stride]
        // and single-sample-only child diagonal `diag_single_c` [n_stages * C_c].
        template <typename StageParFn, typename ParentParFn, typename ChildParFn, typename ElemParFn>
        void factorize(const HierParentMap& hm,
                       const std::vector<float>& diag_full,
                       const std::vector<float>& diag_single_c,
                       StageParFn&& run_stage_parallel,
                       ParentParFn&& run_parent_parallel,
                       ChildParFn&& run_child_parallel,
                       ElemParFn&& run_ms_elem_parallel) {
            const size_t active_len = C_p + C_c;
            if (C_p == 0u) {
                run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                    const size_t off0 = static_cast<size_t>(s0) * stride;
                    const size_t off1 = static_cast<size_t>(s1) * stride;
                    for (size_t i = off0; i < off1; ++i) {
                        diag_inv[i] = 1.0f / std::max(diag_full[i], 1.0e-3f);
                    }
                });
            } else {
                // Stage-parallel: build child inv-diag, b_pc, and Schur complement diagonal S_{s,p}
                std::vector<float> schur_d(static_cast<size_t>(n_stages) * C_p, 1.0f);
                run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                    for (int st = s0; st < s1; ++st) {
                        const float* df  = diag_full.data() + static_cast<size_t>(st) * stride;
                        const float* dsc = diag_single_c.data() + static_cast<size_t>(st) * C_c;
                        float* di        = diag_inv.data() + static_cast<size_t>(st) * stride;
                        float* bs        = b_pc.data() + static_cast<size_t>(st) * C_c;
                        float* sp        = schur_d.data() + static_cast<size_t>(st) * C_p;

                        // Children + bias + surplus inverse diagonal
                        for (size_t c = 0u; c < C_c; ++c) {
                            di[C_p + c] = 1.0f / std::max(df[C_p + c], 1.0e-3f);
                            const uint16_t pid = hm.child_to_parent[c];
                            bs[c] = (pid != HierParentMap::kNoParent)
                                ? (gamma_for_share(hm.parent_share_deg[pid]) * dsc[c])
                                : 0.0f;
                        }
                        for (size_t j = active_len; j < stride; ++j) {
                            di[j] = 1.0f / std::max(df[j], 1.0e-3f);
                        }

                        const float deg_even = ((st >= 2) ? 1.0f : 0.0f) + ((st + 2 < n_stages) ? 1.0f : 0.0f);
                        const float even_diag = use_thomas ? (deg_even * le_p) : 0.0f;

                        for (size_t p = 0u; p < C_p; ++p) {
                            const float dp_full = std::max(df[p], 1.0e-3f);
                            const float dp_base = std::max(dp_full - even_diag, 1.0e-3f);
                            float sub = 0.0f;
                            const uint32_t c0 = hm.p_child_off[p];
                            const uint32_t c1 = hm.p_child_off[p + 1u];
                            for (uint32_t k = c0; k < c1; ++k) {
                                const uint32_t cid = hm.p_child_ids[k];
                                const float bval = bs[cid];
                                if (bval != 0.0f) {
                                    sub += bval * bval * di[C_p + cid];
                                }
                            }
                            const float s_base = std::max(0.10f * dp_base, dp_base - sub);
                            const float s_full = s_base + even_diag;
                            sp[p] = s_full;
                            di[p] = 1.0f / s_full;
                        }
                    }
                });

                if (use_thomas) {
                    // Parent-parallel even/odd tridiagonal LDL^T factorization (stage-major + L2-tiled)
                    run_parent_parallel([&](int /*tid*/, size_t p0, size_t p1) {
                        constexpr size_t kTile = 4096u;
                        const float le2 = le_p * le_p;
                        for (size_t pb = p0; pb < p1; pb += kTile) {
                            const size_t len = std::min(kTile, p1 - pb);
                            for (int par = 0; par < 2; ++par) {
                                if (par >= n_stages) continue;
                                const float* d0_src = schur_d.data() + static_cast<size_t>(par) * C_p + pb;
                                float* inv_cur      = thomas_inv_d.data() + static_cast<size_t>(par) * C_p + pb;
                                for (size_t k = 0; k < len; ++k) {
                                    inv_cur[k] = 1.0f / std::max(d0_src[k], 1.0e-4f);
                                }
                                for (int st = par + 2; st < n_stages; st += 2) {
                                    const float* a_src    = schur_d.data() + static_cast<size_t>(st) * C_p + pb;
                                    const float* inv_prev = thomas_inv_d.data() + static_cast<size_t>(st - 2) * C_p + pb;
                                    float* inv_dst        = thomas_inv_d.data() + static_cast<size_t>(st) * C_p + pb;
                                    for (size_t k = 0; k < len; ++k) {
                                        inv_dst[k] = 1.0f / std::max(a_src[k] - le2 * inv_prev[k], 1.0e-4f);
                                    }
                                }
                            }
                        }
                    });
                }
            }

            if (use_child_thomas) {
                // Child-parallel even/odd tridiagonal LDL^T factorization of T_c (stage-major + L2-tiled)
                run_child_parallel([&](int /*tid*/, size_t c0, size_t c1) {
                    constexpr size_t kTile = 4096u;
                    for (size_t cb = c0; cb < c1; cb += kTile) {
                        const size_t len = std::min(kTile, c1 - cb);
                        const float* lec_p = le_c_vec.data() + cb;
                        for (int par = 0; par < 2; ++par) {
                            if (par >= n_stages) continue;
                            const float* d0_src = diag_full.data() + static_cast<size_t>(par) * stride + C_p + cb;
                            float* inv_cur      = thomas_inv_dc.data() + static_cast<size_t>(par) * C_c + cb;
                            for (size_t k = 0; k < len; ++k) {
                                inv_cur[k] = 1.0f / std::max(d0_src[k], 1.0e-4f);
                            }
                            for (int st = par + 2; st < n_stages; st += 2) {
                                const float* a_src    = diag_full.data() + static_cast<size_t>(st) * stride + C_p + cb;
                                const float* inv_prev = thomas_inv_dc.data() + static_cast<size_t>(st - 2) * C_c + cb;
                                float* inv_dst        = thomas_inv_dc.data() + static_cast<size_t>(st) * C_c + cb;
                                for (size_t k = 0; k < len; ++k) {
                                    const float le2 = lec_p[k] * lec_p[k];
                                    const float a   = std::max(a_src[k], 1.0e-4f);
                                    inv_dst[k] = 1.0f / std::max(a - le2 * inv_prev[k], 1.0e-4f);
                                }
                            }
                        }
                    }
                });
            }

            // Coarse-6 & Global-1 blocks: strictly SPD diagonal on active_len, 0 on unused bias/surplus
            if (total_blocks > n_stages) {
                run_ms_elem_parallel([&](int /*tid*/, size_t j0, size_t j1) {
                    for (int blk = n_stages; blk < total_blocks; ++blk) {
                        const float* df = diag_full.data() + static_cast<size_t>(blk) * stride;
                        float* di       = diag_inv.data() + static_cast<size_t>(blk) * stride;
                        for (size_t j = j0; j < j1; ++j) {
                            di[j] = 1.0f / std::max(df[j], 1.0e-3f);
                        }
                    }
                });
                for (int blk = n_stages; blk < total_blocks; ++blk) {
                    float* di = diag_inv.data() + static_cast<size_t>(blk) * stride;
                    for (size_t j = active_len; j < stride; ++j) {
                        di[j] = 0.0f;
                    }
                }
            }
        }

        // Backward-compatible 3-callback overload
        template <typename StageParFn, typename ParentParFn, typename ChildParFn>
        void factorize(const HierParentMap& hm,
                       const std::vector<float>& diag_full,
                       const std::vector<float>& diag_single_c,
                       StageParFn&& run_stage_parallel,
                       ParentParFn&& run_parent_parallel,
                       ChildParFn&& run_child_parallel) {
            auto serial_ms = [&](auto&& fn) { fn(0, static_cast<size_t>(0), C_p + C_c); };
            factorize(hm, diag_full, diag_single_c,
                      std::forward<StageParFn>(run_stage_parallel),
                      std::forward<ParentParFn>(run_parent_parallel),
                      std::forward<ChildParFn>(run_child_parallel),
                      serial_ms);
        }

        // Backward-compatible 2-callback overload (when !use_child_thomas)
        template <typename StageParFn, typename ParentParFn>
        void factorize(const HierParentMap& hm,
                       const std::vector<float>& diag_full,
                       const std::vector<float>& diag_single_c,
                       StageParFn&& run_stage_parallel,
                       ParentParFn&& run_parent_parallel) {
            auto serial_child = [&](auto&& fn) { fn(0, static_cast<size_t>(0), C_c); };
            auto serial_ms    = [&](auto&& fn) { fn(0, static_cast<size_t>(0), C_p + C_c); };
            factorize(hm, diag_full, diag_single_c,
                      std::forward<StageParFn>(run_stage_parallel),
                      std::forward<ParentParFn>(run_parent_parallel),
                      serial_child, serial_ms);
        }

        // Apply z = M^{-1} r (3-pass strict SPD congruence: Q -> block_diag(T_p^{-1}, T_c^{-1}) -> Q^T)
        template <typename StageParFn, typename ParentParFn, typename ChildParFn, typename ElemParFn>
        void apply(const HierParentMap& hm,
                   const std::vector<float>& r_vec,
                   std::vector<float>& z_vec,
                   StageParFn&& run_stage_parallel,
                   ParentParFn&& run_parent_parallel,
                   ChildParFn&& run_child_parallel,
                   ElemParFn&& run_ms_elem_parallel) const {
            const size_t active_len = C_p + C_c;
            if (C_p == 0u) {
                if (!use_child_thomas) {
                    run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                        const size_t off0 = static_cast<size_t>(s0) * stride;
                        const size_t off1 = static_cast<size_t>(s1) * stride;
                        for (size_t i = off0; i < off1; ++i) {
                            z_vec[i] = diag_inv[i] * r_vec[i];
                        }
                    });
                } else {
                    run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                        for (int st = s0; st < s1; ++st) {
                            const float* rs = r_vec.data() + static_cast<size_t>(st) * stride;
                            const float* di = diag_inv.data() + static_cast<size_t>(st) * stride;
                            float* zs       = z_vec.data() + static_cast<size_t>(st) * stride;
                            for (size_t j = C_c; j < stride; ++j) {
                                zs[j] = di[j] * rs[j];
                            }
                        }
                    });
                    run_child_parallel([&](int /*tid*/, size_t c0, size_t c1) {
                        constexpr size_t kChunk = 4096u;
                        for (size_t cb = c0; cb < c1; cb += kChunk) {
                            const size_t len = std::min(kChunk, c1 - cb);
                            const float* lec_p = le_c_vec.data() + cb;
                            for (int par = 0; par < 2; ++par) {
                                if (par >= n_stages) continue;
                                {
                                    const float* r0 = r_vec.data() + static_cast<size_t>(par) * stride + cb;
                                    float* z0       = z_vec.data() + static_cast<size_t>(par) * stride + cb;
                                    std::copy(r0, r0 + len, z0);
                                }
                                int last_st = par;
                                for (int st = par + 2; st < n_stages; st += 2) {
                                    const float* rs       = r_vec.data() + static_cast<size_t>(st) * stride + cb;
                                    const float* z_prev   = z_vec.data() + static_cast<size_t>(st - 2) * stride + cb;
                                    const float* inv_prev = thomas_inv_dc.data() + static_cast<size_t>(st - 2) * C_c + cb;
                                    float* zs             = z_vec.data() + static_cast<size_t>(st) * stride + cb;
                                    for (size_t k = 0; k < len; ++k) {
                                        zs[k] = rs[k] + (lec_p[k] * inv_prev[k]) * z_prev[k];
                                    }
                                    last_st = st;
                                }
                                {
                                    const float* inv_last = thomas_inv_dc.data() + static_cast<size_t>(last_st) * C_c + cb;
                                    float* z_last         = z_vec.data() + static_cast<size_t>(last_st) * stride + cb;
                                    for (size_t k = 0; k < len; ++k) z_last[k] *= inv_last[k];
                                }
                                for (int st = last_st - 2; st >= par; st -= 2) {
                                    const float* z_next = z_vec.data() + static_cast<size_t>(st + 2) * stride + cb;
                                    const float* inv_s  = thomas_inv_dc.data() + static_cast<size_t>(st) * C_c + cb;
                                    float* zs           = z_vec.data() + static_cast<size_t>(st) * stride + cb;
                                    for (size_t k = 0; k < len; ++k) {
                                        zs[k] = (zs[k] + lec_p[k] * z_next[k]) * inv_s[k];
                                    }
                                }
                            }
                        }
                    });
                }
            } else {
                // Pass 1 (stage parallel): y_p = r_p - B^T D_c^{-1} r_c, plus bias/surplus
                run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                    for (int st = s0; st < s1; ++st) {
                        const float* rs = r_vec.data() + static_cast<size_t>(st) * stride;
                        const float* di = diag_inv.data() + static_cast<size_t>(st) * stride;
                        const float* bs = b_pc.data() + static_cast<size_t>(st) * C_c;
                        float* zs       = z_vec.data() + static_cast<size_t>(st) * stride;

                        for (size_t p = 0u; p < C_p; ++p) {
                            float yp = rs[p];
                            const uint32_t c0 = hm.p_child_off[p];
                            const uint32_t c1 = hm.p_child_off[p + 1u];
                            for (uint32_t k = c0; k < c1; ++k) {
                                const uint32_t cid = hm.p_child_ids[k];
                                const float bval = bs[cid];
                                if (bval != 0.0f) {
                                    yp -= bval * di[C_p + cid] * rs[C_p + cid];
                                }
                            }
                            zs[p] = use_thomas ? yp : (di[p] * yp);
                        }
                        for (size_t j = active_len; j < stride; ++j) {
                            zs[j] = di[j] * rs[j];
                        }
                    }
                });

                // Pass 2a (parent parallel): solve T_p z_p = y_p via even/odd Thomas (stage-major + L2-tiled in-place)
                if (use_thomas) {
                    run_parent_parallel([&](int /*tid*/, size_t p0, size_t p1) {
                        constexpr size_t kChunk = 4096u;
                        for (size_t pb = p0; pb < p1; pb += kChunk) {
                            const size_t len = std::min(kChunk, p1 - pb);
                            for (int par = 0; par < 2; ++par) {
                                if (par >= n_stages) continue;
                                int last_st = par;
                                for (int st = par + 2; st < n_stages; st += 2) {
                                    const float* z_prev   = z_vec.data() + static_cast<size_t>(st - 2) * stride + pb;
                                    const float* inv_prev = thomas_inv_d.data() + static_cast<size_t>(st - 2) * C_p + pb;
                                    float* zs             = z_vec.data() + static_cast<size_t>(st) * stride + pb;
                                    for (size_t k = 0; k < len; ++k) {
                                        zs[k] += (le_p * inv_prev[k]) * z_prev[k];
                                    }
                                    last_st = st;
                                }
                                {
                                    const float* inv_last = thomas_inv_d.data() + static_cast<size_t>(last_st) * C_p + pb;
                                    float* z_last         = z_vec.data() + static_cast<size_t>(last_st) * stride + pb;
                                    for (size_t k = 0; k < len; ++k) z_last[k] *= inv_last[k];
                                }
                                for (int st = last_st - 2; st >= par; st -= 2) {
                                    const float* z_next = z_vec.data() + static_cast<size_t>(st + 2) * stride + pb;
                                    const float* inv_s  = thomas_inv_d.data() + static_cast<size_t>(st) * C_p + pb;
                                    float* zs           = z_vec.data() + static_cast<size_t>(st) * stride + pb;
                                    for (size_t k = 0; k < len; ++k) {
                                        zs[k] = (zs[k] + le_p * z_next[k]) * inv_s[k];
                                    }
                                }
                            }
                        }
                    });
                }

                // Pass 2b (child parallel): solve T_c u_c = r_c via even/odd Thomas (stage-major + L2-tiled in-place)
                if (use_child_thomas) {
                    run_child_parallel([&](int /*tid*/, size_t c0, size_t c1) {
                        constexpr size_t kChunk = 4096u;
                        for (size_t cb = c0; cb < c1; cb += kChunk) {
                            const size_t len = std::min(kChunk, c1 - cb);
                            const float* lec_p = le_c_vec.data() + cb;
                            for (int par = 0; par < 2; ++par) {
                                if (par >= n_stages) continue;
                                {
                                    const float* r0 = r_vec.data() + static_cast<size_t>(par) * stride + C_p + cb;
                                    float* z0       = z_vec.data() + static_cast<size_t>(par) * stride + C_p + cb;
                                    std::copy(r0, r0 + len, z0);
                                }
                                int last_st = par;
                                for (int st = par + 2; st < n_stages; st += 2) {
                                    const float* rs       = r_vec.data() + static_cast<size_t>(st) * stride + C_p + cb;
                                    const float* z_prev   = z_vec.data() + static_cast<size_t>(st - 2) * stride + C_p + cb;
                                    const float* inv_prev = thomas_inv_dc.data() + static_cast<size_t>(st - 2) * C_c + cb;
                                    float* zs             = z_vec.data() + static_cast<size_t>(st) * stride + C_p + cb;
                                    for (size_t k = 0; k < len; ++k) {
                                        zs[k] = rs[k] + (lec_p[k] * inv_prev[k]) * z_prev[k];
                                    }
                                    last_st = st;
                                }
                                {
                                    const float* inv_last = thomas_inv_dc.data() + static_cast<size_t>(last_st) * C_c + cb;
                                    float* z_last         = z_vec.data() + static_cast<size_t>(last_st) * stride + C_p + cb;
                                    for (size_t k = 0; k < len; ++k) z_last[k] *= inv_last[k];
                                }
                                for (int st = last_st - 2; st >= par; st -= 2) {
                                    const float* z_next = z_vec.data() + static_cast<size_t>(st + 2) * stride + C_p + cb;
                                    const float* inv_s  = thomas_inv_dc.data() + static_cast<size_t>(st) * C_c + cb;
                                    float* zs           = z_vec.data() + static_cast<size_t>(st) * stride + C_p + cb;
                                    for (size_t k = 0; k < len; ++k) {
                                        zs[k] = (zs[k] + lec_p[k] * z_next[k]) * inv_s[k];
                                    }
                                }
                            }
                        }
                    });
                }

                // Pass 3 (stage parallel): z_c = u_c - D_c^{-1} B z_p
                run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                    for (int st = s0; st < s1; ++st) {
                        const float* rs = r_vec.data() + static_cast<size_t>(st) * stride;
                        const float* di = diag_inv.data() + static_cast<size_t>(st) * stride;
                        const float* bs = b_pc.data() + static_cast<size_t>(st) * C_c;
                        float* zs       = z_vec.data() + static_cast<size_t>(st) * stride;

                        if (use_child_thomas) {
                            for (size_t c = 0u; c < C_c; ++c) {
                                const uint16_t pid = hm.child_to_parent[c];
                                if (pid != HierParentMap::kNoParent) {
                                    zs[C_p + c] -= di[C_p + c] * bs[c] * zs[pid];
                                }
                            }
                        } else {
                            for (size_t c = 0u; c < C_c; ++c) {
                                const uint16_t pid = hm.child_to_parent[c];
                                float rc = rs[C_p + c];
                                if (pid != HierParentMap::kNoParent) {
                                    rc -= bs[c] * zs[pid];
                                }
                                zs[C_p + c] = di[C_p + c] * rc;
                            }
                        }
                    }
                });
            }

            // Coarse-6 & Global-1 blocks: diagonal SPD apply
            if (total_blocks > n_stages) {
                run_ms_elem_parallel([&](int /*tid*/, size_t j0, size_t j1) {
                    for (int blk = n_stages; blk < total_blocks; ++blk) {
                        const float* rs = r_vec.data() + static_cast<size_t>(blk) * stride;
                        const float* di = diag_inv.data() + static_cast<size_t>(blk) * stride;
                        float* zs       = z_vec.data() + static_cast<size_t>(blk) * stride;
                        for (size_t j = j0; j < j1; ++j) {
                            zs[j] = di[j] * rs[j];
                        }
                    }
                });
                for (int blk = n_stages; blk < total_blocks; ++blk) {
                    float* zs = z_vec.data() + static_cast<size_t>(blk) * stride;
                    for (size_t j = active_len; j < stride; ++j) {
                        zs[j] = 0.0f;
                    }
                }
            }
        }

        // Backward-compatible 3-callback overload
        template <typename StageParFn, typename ParentParFn, typename ChildParFn>
        void apply(const HierParentMap& hm,
                   const std::vector<float>& r_vec,
                   std::vector<float>& z_vec,
                   StageParFn&& run_stage_parallel,
                   ParentParFn&& run_parent_parallel,
                   ChildParFn&& run_child_parallel) const {
            auto serial_ms = [&](auto&& fn) { fn(0, static_cast<size_t>(0), C_p + C_c); };
            apply(hm, r_vec, z_vec,
                  std::forward<StageParFn>(run_stage_parallel),
                  std::forward<ParentParFn>(run_parent_parallel),
                  std::forward<ChildParFn>(run_child_parallel),
                  serial_ms);
        }

        // Backward-compatible 2-callback overload
        template <typename StageParFn, typename ParentParFn>
        void apply(const HierParentMap& hm,
                   const std::vector<float>& r_vec,
                   std::vector<float>& z_vec,
                   StageParFn&& run_stage_parallel,
                   ParentParFn&& run_parent_parallel) const {
            auto serial_child = [&](auto&& fn) { fn(0, static_cast<size_t>(0), C_c); };
            auto serial_ms    = [&](auto&& fn) { fn(0, static_cast<size_t>(0), C_p + C_c); };
            apply(hm, r_vec, z_vec,
                  std::forward<StageParFn>(run_stage_parallel),
                  std::forward<ParentParFn>(run_parent_parallel),
                  serial_child, serial_ms);
        }
    };

    P2CorePipelineReport train_from_ring_v2(const MmapRingBufferV2& ring,
                                            const std::string& out_path,
                                            const P2CoreTrainConfig& cfg,
                                            const MmapRingBufferV2* extra_ring = nullptr,
                                            const MmapRingBufferV2* dag_ring = nullptr,
                                            const MmapRingBufferV2* extra_ring2 = nullptr,
                                            const MmapRingBufferV2* extra_ring3 = nullptr,
                                            const MmapRingBufferV2* extra_ring4 = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        P2CorePipelineReport rep{};

        const uint64_t N1 = ring.size();
        const uint64_t N2 = (extra_ring != nullptr) ? extra_ring->size() : 0ULL;
        const uint64_t start2 = (N2 > 0ULL && cfg.extra_tail_window > 0ULL && N2 > cfg.extra_tail_window)
            ? (N2 - cfg.extra_tail_window) : 0ULL;
        const uint64_t N2_eff = (N2 > start2) ? (N2 - start2) : 0ULL;
        const uint64_t N12 = N1 + N2_eff;

        const uint64_t N2b = (extra_ring2 != nullptr) ? extra_ring2->size() : 0ULL;
        const uint64_t start2b = (N2b > 0ULL && cfg.extra2_tail_window > 0ULL && N2b > cfg.extra2_tail_window)
            ? (N2b - cfg.extra2_tail_window) : 0ULL;
        const uint64_t N2b_eff = (N2b > start2b) ? (N2b - start2b) : 0ULL;
        const uint64_t N123 = N12 + N2b_eff;

        const uint64_t N2c = (extra_ring3 != nullptr) ? extra_ring3->size() : 0ULL;
        const uint64_t start2c = (N2c > 0ULL && cfg.extra3_tail_window > 0ULL && N2c > cfg.extra3_tail_window)
            ? (N2c - cfg.extra3_tail_window) : 0ULL;
        const uint64_t N2c_eff = (N2c > start2c) ? (N2c - start2c) : 0ULL;
        const uint64_t N1234 = N123 + N2c_eff;

        const uint64_t N2d = (extra_ring4 != nullptr) ? extra_ring4->size() : 0ULL;
        const uint64_t start2d = (N2d > 0ULL && cfg.extra4_tail_window > 0ULL && N2d > cfg.extra4_tail_window)
            ? (N2d - cfg.extra4_tail_window) : 0ULL;
        const uint64_t N2d_eff = (N2d > start2d) ? (N2d - start2d) : 0ULL;
        const uint64_t N12345 = N1234 + N2d_eff;

        const uint64_t N3 = (dag_ring != nullptr) ? dag_ring->size() : 0ULL;
        const uint64_t total_n = N12345 + N3;
        if (total_n < 16ULL) return rep;

        auto at_merged = [&](uint64_t gidx) -> const Sample32& {
            if (gidx < N1)     return ring.at_logical(gidx);
            if (gidx < N12)    return extra_ring->at_logical(start2 + (gidx - N1));
            if (gidx < N123)   return extra_ring2->at_logical(start2b + (gidx - N12));
            if (gidx < N1234)  return extra_ring3->at_logical(start2c + (gidx - N123));
            if (gidx < N12345) return extra_ring4->at_logical(start2d + (gidx - N1234));
            return dag_ring->at_logical(gidx - N12345);
        };
        auto ownership_at_merged = [&](uint64_t gidx) noexcept -> Ownership16 {
            if (gidx < N1)     return ring.ownership_at_logical(gidx);
            if (gidx < N12)    return extra_ring->ownership_at_logical(start2 + (gidx - N1));
            if (gidx < N123)   return extra_ring2->ownership_at_logical(start2b + (gidx - N12));
            if (gidx < N1234)  return extra_ring3->ownership_at_logical(start2c + (gidx - N123));
            if (gidx < N12345) return extra_ring4->ownership_at_logical(start2d + (gidx - N1234));
            return dag_ring->ownership_at_logical(gidx - N12345);
        };
        auto is_extra_idx = [&](uint64_t gidx) noexcept -> bool {
            return gidx >= N1 && gidx < N12;
        };
        auto is_extra2_idx = [&](uint64_t gidx) noexcept -> bool {
            return gidx >= N12 && gidx < N123;
        };
        auto is_extra3_idx = [&](uint64_t gidx) noexcept -> bool {
            return gidx >= N123 && gidx < N1234;
        };
        auto is_extra4_idx = [&](uint64_t gidx) noexcept -> bool {
            return gidx >= N1234 && gidx < N12345;
        };
        auto is_dag_idx = [&](uint64_t gidx) noexcept -> bool {
            return gidx >= N12345;
        };

        // Build P2-HPF parent projection tables for all 9/10-cell pattern types (types 0..6):
        //   0: Edge+2X       (10c) -> parent 8c (cells 0..7, 6561 states)
        //   1: Edge+2C       (10c) -> parent 8c (cells 0..7, 6561 states)
        //   2: Corner3x3      (9c) -> parent 7c (cells 0..6, 2187 states)
        //   3: Corner3x3+Diag(10c) -> parent 8c (cells 0..7, 6561 states)
        //   4: Corner2x5     (10c) -> parent 8c (cells 0,1,2,3,5,6,7,8, 6561 states)
        //   5: Corner10_tri  (10c) -> parent 8c (cells 0..7, 6561 states)
        //   6: Inner3x3       (9c) -> parent 7c (cells 0..6, 2187 states)
        const auto& tbl = EvalT::tables();
        struct ParentMap {
            uint32_t total_parent_states = 0;
            std::array<uint32_t, kNumTypes> type_p_off{};
            std::array<uint32_t, kNumTypes> type_p_cnt{};
            std::array<uint8_t,  kNumTypes> type_has_p{};
            std::array<std::vector<uint16_t>, kNumTypes> proj; // child state -> local parent state
            std::array<uint32_t, kNumPatterns> pat_p_off{};
            std::array<uint8_t,  kNumPatterns> pat_has_p{};
            std::array<uint8_t,  kNumPatterns> pat_tid{};
        };
        ParentMap pmap{};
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

        // Deterministic 95/5 split respecting Sample32 pair boundaries (even/odd slots)
        // Uses ring write-order index only (no gen_id inversion / no 3x duplication).
        std::vector<uint64_t> train_idx;
        std::vector<uint64_t> recent_idx;
        std::vector<uint64_t> old_idx;
        std::vector<uint64_t> val_idx;
        std::vector<uint64_t> train_pairs; // even slot index of valid Sample32 pairs
        std::vector<uint64_t> val_pairs;
        train_idx.reserve(static_cast<size_t>(total_n));
        val_idx.reserve(static_cast<size_t>(total_n / 18 + 64));

        const int n_stages = (cfg.num_stages == 60) ? 60 : EvalT::kDefaultStages;
        const bool is_60   = (n_stages == 60);
        auto stage_of = [is_60](int ply) noexcept -> int {
            return is_60 ? std::clamp(ply, 0, 59) : EvalT::stage_for_ply(ply);
        };
        auto mid22_of = [is_60](int st_id) noexcept -> int {
            return is_60 ? EvalT::stage_for_ply(st_id) : st_id;
        };
        auto coarse_of_st = [&](int st_id) noexcept -> int {
            return EoFmTrainer::coarse_of(mid22_of(st_id));
        };

        auto loss_grad_scalar = [&](int st_id, float pred, float target) noexcept -> float {
            if (!cfg.use_wdl_loss) {
                const float diff = pred - target;
                const float d_hub = (std::abs(diff) <= cfg.huber_delta)
                    ? diff : (diff > 0.0f ? cfg.huber_delta : -cfg.huber_delta);
                if (cfg.wdl_power_alpha <= 0.0f) return d_hub;
                const int ply_est = (n_stages == EvalT::kMaxStages) ? st_id : ((st_id * 60) / std::max(1, n_stages));
                const float tau = (ply_est >= 40) ? 3.5f : 5.0f;
                const float a_p = std::clamp((ply_est >= 40) ? (0.40f * cfg.wdl_power_alpha) : cfg.wdl_power_alpha, 0.0f, 0.85f);
                const float av  = std::clamp(pred / tau, -16.0f, 16.0f);
                const float bv  = std::clamp(target / tau, -16.0f, 16.0f);
                const float pv  = 1.0f / (1.0f + std::exp(-av));
                const float py  = 1.0f / (1.0f + std::exp(-bv));
                const float e   = pv - py;
                const float d_p25 = 10.0f * tau * ((e >= 0.0f) ? 1.0f : -1.0f)
                                  * std::pow(std::abs(e), 1.5f) * pv * (1.0f - pv);
                return (1.0f - a_p) * d_hub + a_p * d_p25;
            }
            const auto bs = EoFmTrainer::band_schedule(mid22_of(st_id) >> 1);
            const float diff = pred - target;
            const float d_hub = (std::abs(diff) <= static_cast<float>(bs.huber_delta))
                ? diff : (diff > 0.0f ? static_cast<float>(bs.huber_delta) : -static_cast<float>(bs.huber_delta));
            const float tau = static_cast<float>(bs.wdl_tau);
            const float av  = std::clamp(pred / tau, -16.0f, 16.0f);
            const float bv  = std::clamp(target / tau, -16.0f, 16.0f);
            const float pv  = 1.0f / (1.0f + std::exp(-av));
            const float py  = 1.0f / (1.0f + std::exp(-bv));
            const float d_wdl = tau * (pv - py);
            return static_cast<float>(bs.hub_ratio) * d_hub + static_cast<float>(bs.wdl_ratio) * d_wdl;
        };

        const uint64_t recent_start = (cfg.recent_window > 0 && N12345 > cfg.recent_window)
            ? (N12345 - cfg.recent_window) : 0ULL;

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
        if (train_idx.empty() || val_idx.empty()) return rep;
        rep.train_count = train_idx.size();
        rep.val_count   = val_idx.size();

        // Float32 parameters + AdamW moments per stage
        const uint32_t P_STATES = pmap.total_parent_states;
        struct StageFP32 {
            std::vector<float> w;      // child residual weights
            std::vector<float> w_m;
            std::vector<float> w_v;
            std::vector<uint32_t> w_step;

            std::vector<float> pw;     // P2-HPF parent weights
            std::vector<float> pw_m;
            std::vector<float> pw_v;
            std::vector<uint32_t> pw_step;

            float bias = 0.0f, bias_m = 0.0f, bias_v = 0.0f;
            uint32_t bias_step = 0u;

            std::array<float, kSurplusStates>    surplus{};
            std::array<float, kSurplusStates>    surplus_m{};
            std::array<float, kSurplusStates>    surplus_v{};
            std::array<uint32_t, kSurplusStates> surplus_step{};

            std::array<float, kParityStates>     parity{};
            std::array<float, kParityStates>     parity_m{};
            std::array<float, kParityStates>     parity_v{};
            std::array<uint32_t, kParityStates>  parity_step{};

            std::array<float, kPotMobStates>     potmob{};
            std::array<float, kPotMobStates>     potmob_m{};
            std::array<float, kPotMobStates>     potmob_v{};
            std::array<uint32_t, kPotMobStates>  potmob_step{};

            std::array<float, kEdgeStabStates>   estab{};
            std::array<float, kEdgeStabStates>   estab_m{};
            std::array<float, kEdgeStabStates>   estab_v{};
            std::array<uint32_t, kEdgeStabStates> estab_step{};

            float nl_w1[kNlHidden][kNumGroups]{};
            float nl_w1_m[kNlHidden][kNumGroups]{};
            float nl_w1_v[kNlHidden][kNumGroups]{};
            float nl_b1[kNlHidden]{};
            float nl_b1_m[kNlHidden]{};
            float nl_b1_v[kNlHidden]{};
            float nl_w2[kNlHidden]{};
            float nl_w2_m[kNlHidden]{};
            float nl_w2_v[kNlHidden]{};
            uint32_t nl_step = 0u;
            bool  nl_enabled = false;

            float qb_w[kQuadBilinearDim]{};
            bool  qb_enabled = false;

            std::vector<float> var;
            std::vector<float> var_g2;

            explicit StageFP32(uint32_t p_states, bool alloc_adamw = true)
                : w(kTotalStates, 0.0f),
                  w_m(alloc_adamw ? kTotalStates : 0u, 0.0f),
                  w_v(alloc_adamw ? kTotalStates : 0u, 0.0f),
                  w_step(alloc_adamw ? kTotalStates : 0u, 0u),
                  pw(alloc_adamw ? p_states : 0u, 0.0f),
                  pw_m(alloc_adamw ? p_states : 0u, 0.0f),
                  pw_v(alloc_adamw ? p_states : 0u, 0.0f),
                  pw_step(alloc_adamw ? p_states : 0u, 0u),
                  var(kVarStates, 0.0f), var_g2(kVarStates, 1.0e-3f) {}
        };

        std::vector<StageFP32> stages;
        stages.reserve(static_cast<size_t>(n_stages));
        for (int st = 0; st < n_stages; ++st) stages.emplace_back(P_STATES, !cfg.use_pcg);

        // Zero-inference-overhead Global-1 + Coarse-6 (+ Mid-22 when 60st) cross-stage residual levels
        struct ResidualLevel {
            std::vector<float> w, w_m, w_v;
            std::vector<uint32_t> w_step;
            std::vector<float> pw, pw_m, pw_v;
            std::vector<uint32_t> pw_step;
            std::array<float, kSurplusStates>    surplus{};
            std::array<float, kSurplusStates>    surplus_m{};
            std::array<float, kSurplusStates>    surplus_v{};
            std::array<uint32_t, kSurplusStates> surplus_step{};
            std::array<float, kParityStates>     parity{};
            std::array<float, kParityStates>     parity_m{};
            std::array<float, kParityStates>     parity_v{};
            std::array<uint32_t, kParityStates>  parity_step{};
            std::array<float, kPotMobStates>     potmob{};
            std::array<float, kPotMobStates>     potmob_m{};
            std::array<float, kPotMobStates>     potmob_v{};
            std::array<uint32_t, kPotMobStates>  potmob_step{};
            std::array<float, kEdgeStabStates>   estab{};
            std::array<float, kEdgeStabStates>   estab_m{};
            std::array<float, kEdgeStabStates>   estab_v{};
            std::array<uint32_t, kEdgeStabStates> estab_step{};
            explicit ResidualLevel(uint32_t p_states, bool alloc = true)
                : w(alloc ? kTotalStates : 0u, 0.0f),
                  w_m(alloc ? kTotalStates : 0u, 0.0f),
                  w_v(alloc ? kTotalStates : 0u, 0.0f),
                  w_step(alloc ? kTotalStates : 0u, 0u),
                  pw(alloc ? p_states : 0u, 0.0f),
                  pw_m(alloc ? p_states : 0u, 0.0f),
                  pw_v(alloc ? p_states : 0u, 0.0f),
                  pw_step(alloc ? p_states : 0u, 0u) {}
        };
        ResidualLevel glob_lvl(P_STATES, !cfg.use_pcg);
        std::vector<ResidualLevel> c6_lvls;
        if (!cfg.use_pcg) {
            c6_lvls.reserve(kNumCoarse);
            for (int c = 0; c < kNumCoarse; ++c) c6_lvls.emplace_back(P_STATES, true);
        }
        std::vector<ResidualLevel> mid22_lvls;
        if (!cfg.use_pcg && is_60) {
            mid22_lvls.reserve(EvalT::kDefaultStages);
            for (int m = 0; m < EvalT::kDefaultStages; ++m) mid22_lvls.emplace_back(P_STATES, true);
        }
        bool hier_folded = cfg.use_pcg;

        auto forward_hpf_linear = [&](int st_id, const uint16_t eff[kNumPatterns],
                                      float g_out[kNumGroups], int disc_p = 0,
                                      uint8_t par_idx = 0u, uint8_t pot_idx = 32u,
                                      uint8_t stab_idx = 16u) noexcept -> float {
            const auto& st = stages[static_cast<size_t>(st_id)];
            const int c6 = coarse_of_st(st_id);
            const int m22 = mid22_of(st_id);
            float sum = st.bias;
            if constexpr (kHasSurplus) {
                const size_t dp = static_cast<size_t>(std::clamp(disc_p, 0, kSurplusStates - 1));
                float sv = st.surplus[dp];
                if (!hier_folded) {
                    sv += glob_lvl.surplus[dp] + c6_lvls[static_cast<size_t>(c6)].surplus[dp];
                    if (is_60) sv += mid22_lvls[static_cast<size_t>(m22)].surplus[dp];
                }
                sum += sv;
            } else {
                (void)disc_p;
            }
            if constexpr (kHasGlobalFeats) {
                const size_t pi = static_cast<size_t>(kParityCanon[par_idx & 15u]);
                const size_t po = static_cast<size_t>(std::min<int>(pot_idx, kPotMobStates - 1));
                const size_t es = static_cast<size_t>(std::min<int>(stab_idx, kEdgeStabStates - 1));
                float gv = st.parity[pi] + st.potmob[po] + st.estab[es];
                if (!hier_folded) {
                    gv += glob_lvl.parity[pi] + c6_lvls[static_cast<size_t>(c6)].parity[pi]
                        + glob_lvl.potmob[po] + c6_lvls[static_cast<size_t>(c6)].potmob[po]
                        + glob_lvl.estab[es]  + c6_lvls[static_cast<size_t>(c6)].estab[es];
                    if (is_60) {
                        const auto& ml = mid22_lvls[static_cast<size_t>(m22)];
                        gv += ml.parity[pi] + ml.potmob[po] + ml.estab[es];
                    }
                }
                sum += gv;
            } else {
                (void)par_idx; (void)pot_idx; (void)stab_idx;
            }
            for (int grp = 0; grp < kNumGroups; ++grp) {
                const int base = grp * kGroupSize;
                float gs = 0.0f;
                for (int i = 0; i < kGroupSize; ++i) {
                    const int p = base + i;
                    const uint16_t e = eff[p];
                    const uint32_t woff = tbl.w_off[static_cast<size_t>(p)] + e;
                    float val = st.w[woff];
                    if (!hier_folded) {
                        val += glob_lvl.w[woff] + c6_lvls[static_cast<size_t>(c6)].w[woff];
                        if (is_60) val += mid22_lvls[static_cast<size_t>(m22)].w[woff];
                        if (pmap.pat_has_p[static_cast<size_t>(p)]) {
                            const uint8_t tid = pmap.pat_tid[static_cast<size_t>(p)];
                            const uint32_t poff = pmap.pat_p_off[static_cast<size_t>(p)] + pmap.proj[tid][e];
                            val += st.pw[poff] + glob_lvl.pw[poff] + c6_lvls[static_cast<size_t>(c6)].pw[poff];
                            if (is_60) val += mid22_lvls[static_cast<size_t>(m22)].pw[poff];
                        }
                    }
                    gs += val;
                }
                g_out[grp] = gs;
                sum += gs;
            }
            return sum;
        };

        auto forward_nl = [&](const StageFP32& st, const float g_in[kNumGroups],
                              float a_out[kNlHidden], float s_out[kNlHidden]) noexcept -> float {
            float x[kNumGroups];
            for (int k = 0; k < kNumGroups; ++k) x[k] = std::clamp(g_in[k], -31.875f, 31.875f);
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

        auto compute_qb_features_fp32 = [&](const StageFP32& st, const uint16_t eff[kNumPatterns],
                                            uint8_t pmask, uint8_t disc_p, uint8_t disc_o,
                                            double out_f[kQuadBilinearDim]) noexcept {
            const float* w = st.w.data();
            double e_side[4];
            for (int s = 0; s < 4; ++s) {
                e_side[s] = static_cast<double>(w[tbl.w_off[0  + s] + eff[0  + s]])
                          + static_cast<double>(w[tbl.w_off[4  + s] + eff[4  + s]])
                          + static_cast<double>(w[tbl.w_off[56 + s] + eff[56 + s]]);
            }
            const double d7_main = 0.5 * (static_cast<double>(w[tbl.w_off[48] + eff[48]])
                                        + static_cast<double>(w[tbl.w_off[50] + eff[50]]));
            const double d7_anti = 0.5 * (static_cast<double>(w[tbl.w_off[49] + eff[49]])
                                        + static_cast<double>(w[tbl.w_off[51] + eff[51]]));
            double vc[4], ve[4], vi[4], vp[4];
            for (int q = 0; q < 4; ++q) {
                const int q_prev = (q + 3) & 3;
                const double cv = static_cast<double>(w[tbl.w_off[8  + q]      + eff[8  + q]])
                                + static_cast<double>(w[tbl.w_off[12 + q]      + eff[12 + q]])
                                + static_cast<double>(w[tbl.w_off[16 + q]      + eff[16 + q]])
                                + static_cast<double>(w[tbl.w_off[20 + q_prev] + eff[20 + q_prev]])
                                + static_cast<double>(w[tbl.w_off[24 + q]      + eff[24 + q]]);
                vc[q] = std::clamp(cv, -16.0, 16.0);
                ve[q] = std::clamp(0.5 * (e_side[q] + e_side[q_prev]), -16.0, 16.0);
                vi[q] = std::clamp(static_cast<double>(w[tbl.w_off[28 + q] + eff[28 + q]])
                                   + ((q & 1) ? d7_anti : d7_main), -16.0, 16.0);
                vp[q] = ((pmask >> q) & 1u) ? 1.0 : -1.0;
            }
            const double m_ctx = static_cast<double>(static_cast<int>(disc_p) - static_cast<int>(disc_o)) * 0.0625;
            out_f[0] = 0.25 * (vc[0] * ve[0] + vc[1] * ve[1] + vc[2] * ve[2] + vc[3] * ve[3]);
            out_f[1] = 0.25 * (vc[0] * vi[0] + vc[1] * vi[1] + vc[2] * vi[2] + vc[3] * vi[3]);
            out_f[2] = 0.25 * (ve[0] * vi[0] + ve[1] * vi[1] + ve[2] * vi[2] + ve[3] * vi[3]);
            out_f[3] = 0.25 * (vc[0] * vp[0] + vc[1] * vp[1] + vc[2] * vp[2] + vc[3] * vp[3]);
            out_f[4] = 0.25 * (ve[0] * vp[0] + ve[1] * vp[1] + ve[2] * vp[2] + ve[3] * vp[3]);
            out_f[5] = 0.25 * (vc[0] * vc[1] + vc[1] * vc[2] + vc[2] * vc[3] + vc[3] * vc[0]);
            out_f[6] = 0.50 * (vc[0] * vc[2] + vc[1] * vc[3]);
            out_f[7] = 0.25 * (vc[0] + vc[1] + vc[2] + vc[3]) * m_ctx;
        };

        auto forward_qb_fp32 = [&](const StageFP32& st, const uint16_t eff[kNumPatterns],
                                   uint8_t pmask, uint8_t disc_p, uint8_t disc_o) noexcept -> float {
            double f[kQuadBilinearDim];
            compute_qb_features_fp32(st, eff, pmask, disc_p, disc_o, f);
            double res = 0.0;
            for (int i = 0; i < kQuadBilinearDim; ++i) res += static_cast<double>(st.qb_w[i]) * f[i];
            return static_cast<float>(std::clamp(res, -12.0, 12.0));
        };

        const int n_threads = std::max(1, cfg.num_threads);
        auto trainer_pool = std::make_unique<detail::LocalTrainerPool>(n_threads);

        // Precompute validation features once and reuse across PCG, evaluate_val, Phase 2b, and quant audit
        struct ValSampleCache {
            uint16_t eff[kNumPatterns];
            double   target;
            uint8_t  ply;
            uint8_t  stage;
            uint8_t  dp;
            uint8_t  do_c;
            uint8_t  pmask;
            uint8_t  pot_i;
            uint8_t  stab_i;
            uint8_t  is_close;
            uint8_t  my_mob = 0u;
            uint8_t  opp_mob = 0u;
        };
        struct ValPairCache {
            uint16_t e1[kNumPatterns];
            uint16_t e2[kNumPatterns];
            uint8_t  stage;
            uint8_t  dp1, do1, pm1, po1, es1;
            uint8_t  dp2, do2, pm2, po2, es2;
            int8_t   sg1, sg2;
            int8_t   cmp;
        };
        std::vector<ValSampleCache> val_cache(val_idx.size());
        const size_t vp_cache_lim = std::min<size_t>(val_pairs.size(), 20000u);
        std::vector<ValPairCache> val_pair_cache(vp_cache_lim);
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
                    if (cfg.train_dual_screlu && cfg.ds_exact_mob) {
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

        // Phase E38: In-process 6-band GLS multi-teacher weighting & 4B/pos ensemble target cache
        struct EnsTarget4 {
            int16_t  mean_q8 = 0;
            uint16_t std_q8  = 0xFFFFu; // 0xFFFF = invalid / skipped (ply >= distill_max_ply)
        };
        static_assert(sizeof(EnsTarget4) == 4, "EnsTarget4 must be 4 bytes");
        std::vector<EnsTarget4> ens_cache;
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
                        return rep;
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

        auto evaluate_val = [&](bool use_nl, std::vector<double>* per_stage_mae = nullptr) -> P2CoreValReport {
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
                    if constexpr (EvalT::kPatternVer >= 3) {
                        if constexpr (kHasQuadBilinear) {
                            if (use_nl && stages[static_cast<size_t>(st_id)].qb_enabled) {
                                pred += forward_qb_fp32(stages[static_cast<size_t>(st_id)], vc.eff,
                                                        vc.pmask, vc.dp, vc.do_c);
                            }
                        }
                    } else if (use_nl && stages[static_cast<size_t>(st_id)].nl_enabled) {
                        float a[kNlHidden], sv[kNlHidden];
                        pred += forward_nl(stages[static_cast<size_t>(st_id)], g, a, sv);
                    }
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
                    if constexpr (EvalT::kPatternVer >= 3) {
                        if constexpr (kHasQuadBilinear) {
                            if (use_nl && stages[static_cast<size_t>(st_id)].qb_enabled) {
                                p1v += forward_qb_fp32(stages[static_cast<size_t>(st_id)], vp.e1, vp.pm1, vp.dp1, vp.do1);
                                p2v += forward_qb_fp32(stages[static_cast<size_t>(st_id)], vp.e2, vp.pm2, vp.dp2, vp.do2);
                            }
                        }
                    } else if (use_nl && stages[static_cast<size_t>(st_id)].nl_enabled) {
                        float a[kNlHidden], sv[kNlHidden];
                        p1v += forward_nl(stages[static_cast<size_t>(st_id)], g1, a, sv);
                        p2v += forward_nl(stages[static_cast<size_t>(st_id)], g2, a, sv);
                    }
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

        // ---------------------------------------------------------------------
        // Phase 1: P2-HPF Hierarchical Residual + Sparse Mini-Batch AdamW + PairRank
        // ---------------------------------------------------------------------
        constexpr float kBeta1 = 0.90f;
        constexpr float kBeta2 = 0.999f;
        constexpr float kEps   = 1.0e-6f;

        static const std::array<float, 256> inv_bc1_lut = []() {
            std::array<float, 256> a{};
            a[0] = 1.0f;
            for (int i = 1; i < 256; ++i) a[static_cast<size_t>(i)] = 1.0f / (1.0f - std::pow(kBeta1, static_cast<float>(i)));
            return a;
        }();
        static const std::array<float, 4096> inv_bc2_lut = []() {
            std::array<float, 4096> a{};
            a[0] = 1.0f;
            for (int i = 1; i < 4096; ++i) a[static_cast<size_t>(i)] = 1.0f / (1.0f - std::pow(kBeta2, static_cast<float>(i)));
            return a;
        }();

        auto adamw_update = [&](float& param, float& m, float& v, uint32_t& step_cnt,
                                float grad, float lr, float wd, float clamp_abs) noexcept {
            ++step_cnt;
            m = kBeta1 * m + (1.0f - kBeta1) * grad;
            v = kBeta2 * v + (1.0f - kBeta2) * grad * grad;
            const float inv_bc1 = (step_cnt < 256u)  ? inv_bc1_lut[step_cnt]  : 1.0f;
            const float inv_bc2 = (step_cnt < 4096u) ? inv_bc2_lut[step_cnt] : 1.0f;
            const float mhat = m * inv_bc1;
            const float vhat = v * inv_bc2;
            param = std::clamp(param * (1.0f - lr * wd) - lr * mhat / (std::sqrt(vhat) + kEps), -clamp_abs, clamp_abs);
        };

        auto build_epoch_order = [&](std::vector<uint64_t>& out_order) {
            if (cfg.recent_ratio > 0.0f && !recent_idx.empty() && !old_idx.empty()) {
                std::shuffle(recent_idx.begin(), recent_idx.end(), rng_);
                std::shuffle(old_idx.begin(), old_idx.end(), rng_);
                const size_t tot = train_idx.size();
                const size_t n_rec = std::clamp<size_t>(
                    static_cast<size_t>(std::llround(static_cast<double>(cfg.recent_ratio) * static_cast<double>(tot))),
                    1u, tot - 1u);
                const size_t n_old = tot - n_rec;
                out_order.resize(tot);
                for (size_t k = 0; k < n_rec; ++k) out_order[k] = recent_idx[k % recent_idx.size()];
                for (size_t k = 0; k < n_old; ++k) out_order[n_rec + k] = old_idx[k % old_idx.size()];
                std::shuffle(out_order.begin(), out_order.end(), rng_);
            } else {
                out_order = train_idx;
                std::shuffle(out_order.begin(), out_order.end(), rng_);
            }
        };
        std::vector<uint64_t> order;
        const size_t step_sz = static_cast<size_t>(std::max(256, cfg.batch_size));
        const size_t batches_per_ep = (train_idx.size() + step_sz - 1u) / step_sz;

        // Shared across Phase 1 (PCG), Phase 1.5 (QAT), Phase 2a (QB/NL), and Export bias correction
        // E15-A: tail_window applies ONLY to primary ring [0..N1), never extra_ring / extra_ring2
        const uint64_t tail_start = (cfg.tail_window > 0ULL && N1 > cfg.tail_window)
            ? (N1 - cfg.tail_window) : 0ULL;

        auto filter_and_weight_sample = [&](uint64_t idx, const Sample32& s, double& target_d, double& wt,
                                            double* out_hard_target = nullptr) noexcept -> bool {
            const bool is_old = (cfg.tail_window > 0ULL && idx < N1 && idx < tail_start);
            if (is_old && cfg.old_weight <= 0.0f) return false;
            const bool is_d4_leaf = ((s.flags & S32_IS_LEAF_RESEARCH) != 0u);
            if (is_d4_leaf && (cfg.skip_d4_leaves || (cfg.use_pcg && cfg.d4_leaf_weight <= 0.0f))) return false;

            wt = compute_p2core_sample_weight_and_target(s, target_d, cfg.continuous_w_fin);
            const double hard_target = target_d;
            if (out_hard_target != nullptr) *out_hard_target = hard_target;
            if (cfg.adamw_close_weight && !cfg.use_pcg &&
                static_cast<int>(s.ply) < cfg.close_weight_max_ply) {
                const double ys = hard_target / 15.0;
                const double fl = std::clamp(static_cast<double>(cfg.close_weight_floor), 0.05, 1.0);
                wt *= std::max(fl, 1.0 / (1.0 + ys * ys));
            }
            if (!ens_cache.empty() && cfg.distill_alpha > 0.0f &&
                static_cast<int>(s.ply) < cfg.distill_max_ply &&
                !(cfg.extra4_skip_distill && is_extra4_idx(idx))) {
                const auto et = ens_cache[static_cast<size_t>(idx)];
                if (et.std_q8 != 0xFFFFu) {
                    const double ens_mu = static_cast<double>(et.mean_q8) / 256.0;
                    const double ens_sd = static_cast<double>(et.std_q8) / 256.0;
                    double gate = 1.0;
                    if (cfg.distill_tau_u > 0.0f) {
                        const double r = ens_sd / static_cast<double>(cfg.distill_tau_u);
                        gate = std::exp(-0.5 * r * r);
                    }
                    const double akd = std::clamp(static_cast<double>(cfg.distill_alpha) * gate, 0.0, 0.95);
                    target_d = (1.0 - akd) * hard_target + akd * ens_mu;
                }
            }
            if (is_d4_leaf && cfg.use_pcg) {
                wt *= static_cast<double>(cfg.d4_leaf_weight);
            }
            if (is_extra_idx(idx)) {
                wt *= static_cast<double>(cfg.extra_weight);
            } else if (is_extra2_idx(idx)) {
                wt *= static_cast<double>(cfg.extra2_weight);
            } else if (is_extra3_idx(idx)) {
                wt *= static_cast<double>(cfg.extra3_weight);
            } else if (is_extra4_idx(idx)) {
                wt *= static_cast<double>(cfg.extra4_weight);
            } else if (is_dag_idx(idx)) {
                wt *= static_cast<double>(cfg.dag_weight);
            }
            if (is_old) {
                wt *= static_cast<double>(cfg.old_weight);
            }
            const int bk = sample_ts_bound_kind(s);
            if (cfg.use_pcg && (bk == 1 || bk == -1)) return false;
            if (s.ply >= 42) {
                wt *= static_cast<double>(cfg.eg_weight_scale);
            }
            if (bk != 0) {
                wt *= static_cast<double>(cfg.treestrap_weight);
            }
            return wt > 0.0;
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
        std::unique_ptr<HierParentMap> lifted_hmap;
        std::vector<CompactSample>     lifted_samples;
        std::vector<size_t>            lifted_stage_off;
        std::vector<CompactPair>       lifted_pairs;
        std::vector<uint32_t>          lifted_child_obs_cnt;

        if (cfg.use_pcg) {
            if (cfg.use_rcr_pair && cfg.pcg_pair_weight > 0.0f) {
                std::fprintf(stderr,
                    "Warning: use_rcr_pair is not supported in PCG Phase 1 (using standard PCG PairRank); "
                    "RCR ListCE will be applied in QAT Phase 1.5.\n");
            }
            // =================================================================
            // Phase 1 (PCG): E15-A Hierarchical IRLS-PCG
            //   - D4-canonical shared 8c parent hierarchy (v2: 6 parents / 23,652; v1: 4 / 16,686)
            //   - Strictly SPD 2-level Star-Schur + Parent Even/Odd Stage-Thomas preconditioner
            //   - Convex PairRank logistic loss integrated into objective, RHS, Diag, and Ap
            // =================================================================
            lifted_hmap = std::make_unique<HierParentMap>(build_hier_parent_map());
            const HierParentMap& hmap = *lifted_hmap;
            const bool   use_hier     = cfg.pcg_hier && (hmap.C_p > 0u);
            const bool   use_ms       = cfg.pcg_multiscale && (n_stages == 60);
            const int    n_c6         = use_ms ? kNumCoarse : 0;
            const int    n_glob       = use_ms ? 1 : 0;
            const int    total_blocks = n_stages + n_c6 + n_glob;
            const int    glob_blk     = n_stages + n_c6;
            const size_t C_p          = use_hier ? static_cast<size_t>(hmap.C_p) : 0u;
            const size_t C_c          = static_cast<size_t>(hmap.C_c);
            const size_t active_len   = C_p + C_c;
            const size_t S_surp       = kHasSurplus ? static_cast<size_t>(kSurplusStates) : 0u;
            const size_t S_glob       = kHasGlobalFeats ? static_cast<size_t>(kGlobalExtraStates) : 0u;
            const size_t S_tail       = S_surp + S_glob;
            const size_t bias_off     = C_p + C_c;
            const size_t par_off      = bias_off + 1u + S_surp;
            const size_t pot_off      = par_off + static_cast<size_t>(kParityStates);
            const size_t est_off      = pot_off + static_cast<size_t>(kPotMobStates);
            const size_t stride       = C_p + C_c + 1u + S_tail;
            const size_t P_tot        = static_cast<size_t>(total_blocks) * stride;
            const size_t n_apats      = use_hier ? hmap.active_parent_pats.size() : 0u;

            // Pass 1 (parallel count only; no EvalT::extract_indices)
            std::vector<std::vector<size_t>> t_stage_cnt(static_cast<size_t>(n_threads),
                                                         std::vector<size_t>(static_cast<size_t>(n_stages), 0u));
            {
                auto count_worker = [&](int tid) {
                    const size_t i0 = (train_idx.size() * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                    const size_t i1 = (train_idx.size() * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                    auto& scnt = t_stage_cnt[static_cast<size_t>(tid)];
                    for (size_t k = i0; k < i1; ++k) {
                        const uint64_t idx = train_idx[k];
                        const Sample32& s = at_merged(idx);
                        double target_d = 0.0, wt = 0.0;
                        if (!filter_and_weight_sample(idx, s, target_d, wt)) continue;
                        const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                        const int st_id = stage_of(ply);
                        ++scnt[static_cast<size_t>(st_id)];
                    }
                };
                trainer_pool->run(count_worker);
            }

            lifted_stage_off.assign(static_cast<size_t>(n_stages + 1), 0u);
            auto& stage_off = lifted_stage_off;
            std::vector<std::vector<size_t>> t_cursor(static_cast<size_t>(n_threads),
                                                      std::vector<size_t>(static_cast<size_t>(n_stages), 0u));
            for (int st = 0; st < n_stages; ++st) {
                size_t cur = stage_off[static_cast<size_t>(st)];
                for (int t = 0; t < n_threads; ++t) {
                    t_cursor[static_cast<size_t>(t)][static_cast<size_t>(st)] = cur;
                    cur += t_stage_cnt[static_cast<size_t>(t)][static_cast<size_t>(st)];
                }
                stage_off[static_cast<size_t>(st + 1)] = cur;
            }
            const size_t N_pcg = stage_off[static_cast<size_t>(n_stages)];
            lifted_samples.resize(N_pcg);
            auto& samples = lifted_samples;

            // Pass 2 (lock-free parallel direct scatter into samples)
            {
                auto scatter_worker = [&](int tid) {
                    const size_t i0 = (train_idx.size() * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                    const size_t i1 = (train_idx.size() * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                    auto& cur = t_cursor[static_cast<size_t>(tid)];
                    uint16_t eff[kNumPatterns];
                    for (size_t k = i0; k < i1; ++k) {
                        const uint64_t idx = train_idx[k];
                        const Sample32& s = at_merged(idx);
                        double target_d = 0.0, wt = 0.0;
                        if (!filter_and_weight_sample(idx, s, target_d, wt)) continue;

                        const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                        const int st_id = stage_of(ply);
                        EvalT::extract_indices(s.P, s.O, eff);

                        CompactSample cs{};
                        for (int p = 0; p < kNumPatterns; ++p) {
                            cs.local_canon[p] = hmap.raw_to_local_canon[tbl.w_off[static_cast<size_t>(p)] + eff[p]];
                        }
                        cs.target      = static_cast<float>(target_d);
                        cs.base_weight = static_cast<float>(wt);
                        cs.stage       = static_cast<uint8_t>(st_id);
                        cs.is_endgame  = static_cast<uint8_t>(((ply >= 40) ? 1u : 0u) | ((!is_dag_idx(idx) && idx >= recent_start) ? 2u : 0u));
                        cs.disc_p      = static_cast<uint8_t>(bb::popcount(s.P));
                        cs.pad[0]      = static_cast<uint8_t>(bb::popcount(s.O));
                        if constexpr (kHasGlobalFeats) {
                            const uint8_t raw_pm = EvalT::quad_parity_mask(s.P, s.O);
                            cs.pad[1]     = raw_pm;
                            cs.parity_idx = kParityCanon[raw_pm];
                            cs.potmob_idx = EvalT::potmob_diff_idx(s.P, s.O);
                            cs.estab_idx  = EvalT::edge_stab_diff_idx(s.P, s.O);
                        } else {
                            cs.pad[1]     = 0u;
                            cs.parity_idx = 0u;
                            cs.potmob_idx = 32u;
                            cs.estab_idx  = 16u;
                        }
                        samples[cur[static_cast<size_t>(st_id)]++] = cs;
                    }
                };
                trainer_pool->run(scatter_worker);
            }

            // Build stage-contiguous CompactPair array for convex PairRank
            std::vector<size_t> pair_stage_off(static_cast<size_t>(n_stages + 1), 0u);
            lifted_pairs.clear();
            auto& pairs_pcg = lifted_pairs;
            if (cfg.pcg_pair_weight > 0.0f && !train_pairs.empty()) {
                std::vector<std::vector<CompactPair>> t_pairs(static_cast<size_t>(n_threads));
                std::vector<std::vector<size_t>> t_pcnt(static_cast<size_t>(n_threads),
                                                        std::vector<size_t>(static_cast<size_t>(n_stages), 0u));
                auto pair_worker = [&](int tid) {
                    const size_t i0 = (train_pairs.size() * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                    const size_t i1 = (train_pairs.size() * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                    auto& out = t_pairs[static_cast<size_t>(tid)];
                    auto& scnt = t_pcnt[static_cast<size_t>(tid)];
                    out.reserve(i1 - i0);
                    uint16_t e0[kNumPatterns], e1[kNumPatterns];
                    for (size_t k = i0; k < i1; ++k) {
                        const uint64_t idx = train_pairs[k];
                        const bool is_old = (cfg.tail_window > 0ULL && idx < N1 && idx < tail_start);
                        if (is_old && cfg.old_weight <= 0.0f) continue;

                        const Sample32& sa = at_merged(idx);
                        const Sample32& sb = at_merged(idx + 1ULL);
                        const bool a_wins = (sa.root_q_q8 > sb.root_q_q8);
                        const Sample32& sw = a_wins ? sa : sb;
                        const Sample32& sl = a_wins ? sb : sa;
                        const int ply = std::clamp<int>(static_cast<int>(sw.ply), 0, EvalT::kNumPlies - 1);
                        const int st_id = stage_of(ply);
                        float pw = cfg.pcg_pair_weight * ((ply >= 24 && ply <= 44) ? 1.5f : 1.0f);
                        if (is_extra_idx(idx))       pw *= cfg.extra_weight;
                        else if (is_extra2_idx(idx)) pw *= cfg.extra2_weight;
                        else if (is_extra3_idx(idx)) pw *= cfg.extra3_weight;
                        else if (is_extra4_idx(idx)) pw *= cfg.extra4_weight;
                        else if (is_dag_idx(idx))    pw *= cfg.dag_weight;
                        if (is_old)                  pw *= cfg.old_weight;
                        if (pw <= 0.0f) continue;

                        EvalT::extract_indices(sw.P, sw.O, e0);
                        EvalT::extract_indices(sl.P, sl.O, e1);
                        CompactPair cp{};
                        for (int p = 0; p < kNumPatterns; ++p) {
                            const uint32_t woff = tbl.w_off[static_cast<size_t>(p)];
                            cp.local_canon[0][p] = hmap.raw_to_local_canon[woff + e0[p]];
                            cp.local_canon[1][p] = hmap.raw_to_local_canon[woff + e1[p]];
                        }
                        cp.weight    = pw;
                        cp.dy_target = std::clamp(static_cast<float>(sw.root_q_q8 - sl.root_q_q8) / 256.0f, 1.0f, 6.0f);
                        cp.sgn[0]    = ((sw.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1 : 1;
                        cp.sgn[1]    = ((sl.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1 : 1;
                        cp.stage     = static_cast<uint8_t>(st_id);
                        cp.dp[0]     = static_cast<uint8_t>(bb::popcount(sw.P));
                        cp.dp[1]     = static_cast<uint8_t>(bb::popcount(sl.P));
                        if constexpr (kHasGlobalFeats) {
                            cp.par[0] = kParityCanon[EvalT::quad_parity_mask(sw.P, sw.O)];
                            cp.par[1] = kParityCanon[EvalT::quad_parity_mask(sl.P, sl.O)];
                            cp.pot[0] = EvalT::potmob_diff_idx(sw.P, sw.O);
                            cp.pot[1] = EvalT::potmob_diff_idx(sl.P, sl.O);
                            cp.est[0] = EvalT::edge_stab_diff_idx(sw.P, sw.O);
                            cp.est[1] = EvalT::edge_stab_diff_idx(sl.P, sl.O);
                        } else {
                            cp.par[0] = cp.par[1] = 0u;
                            cp.pot[0] = cp.pot[1] = 32u;
                            cp.est[0] = cp.est[1] = 16u;
                        }
                        cp.pad = 0u;
                        out.push_back(cp);
                        ++scnt[static_cast<size_t>(st_id)];
                    }
                };
                trainer_pool->run(pair_worker);
                for (int st = 0; st < n_stages; ++st) {
                    size_t sum_c = 0u;
                    for (int t = 0; t < n_threads; ++t) sum_c += t_pcnt[static_cast<size_t>(t)][static_cast<size_t>(st)];
                    pair_stage_off[static_cast<size_t>(st + 1)] = pair_stage_off[static_cast<size_t>(st)] + sum_c;
                }
                pairs_pcg.resize(pair_stage_off[static_cast<size_t>(n_stages)]);
                std::vector<size_t> cursor(pair_stage_off.begin(), pair_stage_off.begin() + n_stages);
                for (int t = 0; t < n_threads; ++t) {
                    for (const auto& cp : t_pairs[static_cast<size_t>(t)]) {
                        pairs_pcg[cursor[cp.stage]++] = cp;
                    }
                    std::vector<CompactPair>().swap(t_pairs[static_cast<size_t>(t)]);
                }
            }
            const size_t N_pairs = pairs_pcg.size();

            // Regularization schedules (asymmetric parent/child/small/surplus when use_hier)
            const float lam0_p    = cfg.pcg_lam0_parent;
            const float lameven_p = cfg.pcg_lameven_parent;
            const float s_l2      = use_hier ? cfg.pcg_lam0_surplus : (cfg.pcg_lam0 * 0.25f);
            const float s_le      = (use_hier ? cfg.pcg_lameven_child : cfg.pcg_lameven) * 0.5f;
            std::vector<float> lam0_c(C_c, 0.0f);
            std::vector<float> lameven_c(C_c, 0.0f);
            for (size_t j = 0u; j < C_c; ++j) {
                const bool lg = (hmap.canon_is_large[j] != 0u);
                if (use_hier) {
                    lam0_c[j]    = lg ? cfg.pcg_lam0_child    : cfg.pcg_lam0_small;
                    lameven_c[j] = lg ? cfg.pcg_lameven_child : (cfg.pcg_lameven_child * 0.5f);
                } else {
                    lam0_c[j]    = lg ? cfg.pcg_lam0    : (cfg.pcg_lam0 * (2.0f / 3.0f));
                    lameven_c[j] = lg ? cfg.pcg_lameven : (cfg.pcg_lameven * 0.5f);
                }
            }
            std::vector<float> lamodd_edge(static_cast<size_t>(std::max(0, n_stages - 1)), 0.0f);
            for (int s = 0; s + 1 < n_stages; ++s) {
                const int eff_ply = is_60 ? s : ((s * 60) / EvalT::kDefaultStages);
                const float mult = (eff_ply < 20) ? 2.0f : ((eff_ply < 40) ? 1.0f : 0.25f);
                lamodd_edge[static_cast<size_t>(s)] = cfg.pcg_lamodd * mult;
            }
            constexpr float kBiasL2 = 1.0e-3f;
            const float pair_tau      = std::max(0.25f, cfg.pcg_pair_tau);
            const bool  pair_bounded  = cfg.pcg_pair_bounded;
            const float pair_delta    = std::max(0.25f, cfg.pcg_pair_delta);
            const float pair_over_eps = std::max(0.0f, cfg.pcg_pair_over_eps);

            // E19-A: Coarse-6 & Global-1 regularization schedules
            const float lam0_c6_p   = cfg.pcg_lam0_c6_p;
            const float lam0_c6_c   = cfg.pcg_lam0_c6_c;
            const float lam0_c6_s   = cfg.pcg_lam0_c6_s;
            const float lam_c6_adj  = cfg.pcg_lam_c6_adj;
            const float lam0_glob_p = cfg.pcg_lam0_glob_p;
            const float lam0_glob_c = cfg.pcg_lam0_glob_c;
            const float lam0_glob_s = cfg.pcg_lam0_glob_s;

            // Sample-weighted contiguous stage / block / parent / child / ms-elem partitions
            std::vector<int> t_st_begin(static_cast<size_t>(n_threads), 0);
            std::vector<int> t_st_end(static_cast<size_t>(n_threads), 0);
            std::vector<int> t_blk_begin(static_cast<size_t>(n_threads), 0);
            std::vector<int> t_blk_end(static_cast<size_t>(n_threads), 0);
            std::vector<size_t> t_p_begin(static_cast<size_t>(n_threads), 0u);
            std::vector<size_t> t_p_end(static_cast<size_t>(n_threads), 0u);
            std::vector<size_t> t_c_begin(static_cast<size_t>(n_threads), 0u);
            std::vector<size_t> t_c_end(static_cast<size_t>(n_threads), 0u);
            std::vector<size_t> t_ms_begin(static_cast<size_t>(n_threads), 0u);
            std::vector<size_t> t_ms_end(static_cast<size_t>(n_threads), 0u);
            {
                std::vector<uint64_t> st_cost(static_cast<size_t>(n_stages + 1), 0ULL);
                for (int st = 0; st < n_stages; ++st) {
                    const uint64_t ns = stage_off[static_cast<size_t>(st + 1)] - stage_off[static_cast<size_t>(st)];
                    const uint64_t np = pair_stage_off[static_cast<size_t>(st + 1)] - pair_stage_off[static_cast<size_t>(st)];
                    st_cost[static_cast<size_t>(st + 1)] = st_cost[static_cast<size_t>(st)] + ns + 2ULL * np + 2048ULL;
                }
                const uint64_t tot_cost = st_cost[static_cast<size_t>(n_stages)];
                t_st_begin[0] = 0;
                for (int t = 1; t < n_threads; ++t) {
                    const uint64_t target = (tot_cost * static_cast<uint64_t>(t)) / static_cast<uint64_t>(n_threads);
                    int split = static_cast<int>(std::lower_bound(st_cost.begin(), st_cost.end(), target) - st_cost.begin());
                    split = std::clamp(split, t_st_begin[static_cast<size_t>(t - 1)], n_stages);
                    t_st_end[static_cast<size_t>(t - 1)] = split;
                    t_st_begin[static_cast<size_t>(t)]   = split;
                }
                t_st_end[static_cast<size_t>(n_threads - 1)] = n_stages;
            }
            for (int t = 0; t < n_threads; ++t) {
                t_blk_begin[static_cast<size_t>(t)] = (total_blocks * t) / n_threads;
                t_blk_end[static_cast<size_t>(t)]   = (total_blocks * (t + 1)) / n_threads;
                t_p_begin[static_cast<size_t>(t)]   = (C_p * static_cast<size_t>(t)) / static_cast<size_t>(n_threads);
                t_p_end[static_cast<size_t>(t)]     = (C_p * static_cast<size_t>(t + 1)) / static_cast<size_t>(n_threads);
                t_c_begin[static_cast<size_t>(t)]   = (C_c * static_cast<size_t>(t)) / static_cast<size_t>(n_threads);
                t_c_end[static_cast<size_t>(t)]     = (C_c * static_cast<size_t>(t + 1)) / static_cast<size_t>(n_threads);
                const size_t raw_j0 = (active_len * static_cast<size_t>(t)) / static_cast<size_t>(n_threads);
                const size_t raw_j1 = (active_len * static_cast<size_t>(t + 1)) / static_cast<size_t>(n_threads);
                t_ms_begin[static_cast<size_t>(t)]  = (t == 0) ? 0u : (raw_j0 & ~static_cast<size_t>(15u));
                t_ms_end[static_cast<size_t>(t)]    = (t + 1 == n_threads) ? active_len : (raw_j1 & ~static_cast<size_t>(15u));
            }

            // Per-type pattern span offsets for sort-free exact diagonal multiplicity counting
            std::array<int, kNumTypes + 1> type_pat_off{};
            {
                int p = 0;
                for (int tid = 0; tid < kNumTypes; ++tid) {
                    type_pat_off[static_cast<size_t>(tid)] = p;
                    while (p < kNumPatterns && tbl.pats[static_cast<size_t>(p)].type_id == tid) ++p;
                }
                type_pat_off[kNumTypes] = kNumPatterns;
            }
            std::vector<size_t> ptype_apat_off;
            if (use_hier && n_apats > 0u) {
                ptype_apat_off.push_back(0u);
                for (size_t ap = 1u; ap < n_apats; ++ap) {
                    if (hmap.active_parent_pats[ap].parent_type_id != hmap.active_parent_pats[ap - 1u].parent_type_id) {
                        ptype_apat_off.push_back(ap);
                    }
                }
                ptype_apat_off.push_back(n_apats);
            }

            auto run_stage_parallel = [&](auto&& fn) {
                trainer_pool->run([&](int t) {
                    fn(t, t_st_begin[static_cast<size_t>(t)], t_st_end[static_cast<size_t>(t)]);
                });
            };
            auto run_block_parallel = [&](auto&& fn) {
                trainer_pool->run([&](int t) {
                    fn(t, t_blk_begin[static_cast<size_t>(t)], t_blk_end[static_cast<size_t>(t)]);
                });
            };
            auto run_parent_parallel = [&](auto&& fn) {
                if (n_threads == 1 || C_p == 0u) {
                    fn(0, static_cast<size_t>(0), C_p);
                } else {
                    trainer_pool->run([&](int t) {
                        fn(t, t_p_begin[static_cast<size_t>(t)], t_p_end[static_cast<size_t>(t)]);
                    });
                }
            };
            auto run_child_parallel = [&](auto&& fn) {
                if (n_threads == 1 || C_c == 0u) {
                    fn(0, static_cast<size_t>(0), C_c);
                } else {
                    trainer_pool->run([&](int t) {
                        fn(t, t_c_begin[static_cast<size_t>(t)], t_c_end[static_cast<size_t>(t)]);
                    });
                }
            };
            auto run_ms_elem_parallel = [&](auto&& fn) {
                if (n_threads == 1 || active_len == 0u) {
                    fn(0, static_cast<size_t>(0), active_len);
                } else {
                    trainer_pool->run([&](int t) {
                        fn(t, t_ms_begin[static_cast<size_t>(t)], t_ms_end[static_cast<size_t>(t)]);
                    });
                }
            };

            // Count per-(stage, child) observations for rare/unseen audit
            lifted_child_obs_cnt.assign(static_cast<size_t>(n_stages) * C_c, 0u);
            auto& child_obs_cnt = lifted_child_obs_cnt;
            run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                for (int st = s0; st < s1; ++st) {
                    uint32_t* cnts = child_obs_cnt.data() + static_cast<size_t>(st) * C_c;
                    const size_t b0 = stage_off[static_cast<size_t>(st)];
                    const size_t b1 = stage_off[static_cast<size_t>(st + 1)];
                    for (size_t i = b0; i < b1; ++i) {
                        const auto& cs = samples[i];
                        for (int p = 0; p < kNumPatterns; ++p) {
                            cnts[hmap.pat_canon_off[static_cast<size_t>(p)] + cs.local_canon[p]] += 1u;
                        }
                    }
                }
            });

            auto stable_softplus = [](float x) noexcept -> float {
                return (x > 20.0f) ? x : ((x < -20.0f) ? std::exp(x) : std::log1p(std::exp(x)));
            };

            const bool  use_close_w   = cfg.pcg_close_weight;
            const float mid_wdl_alpha = std::clamp(cfg.pcg_wdl_alpha, 0.0f, 1.0f);
            auto pcg_sample_eval = [use_close_w, mid_wdl_alpha, stable_softplus](
                                      float pred, float target, float base_w, bool is_eg,
                                      float& out_loss, float& out_g, float& out_h) noexcept {
                float u = 1.0f;
                if (use_close_w) {
                    const float y_scaled = target / 15.0f;
                    u = std::max(0.15f, 1.0f / (1.0f + y_scaled * y_scaled));
                }
                const float W     = base_w * u;
                const float delta = is_eg ? 6.0f : 8.0f;
                const float tau   = is_eg ? 3.5f : 5.0f;
                const float awdl  = is_eg ? (0.5f * mid_wdl_alpha) : mid_wdl_alpha;
                const float e     = pred - target;
                const float ae    = std::abs(e);
                const float l_hub = (ae <= delta) ? (0.5f * e * e) : (delta * (ae - 0.5f * delta));
                const float g_hub = std::clamp(e, -delta, delta);
                const float h_hub = std::min(1.0f, delta / std::max(ae, 1.0e-6f));

                const float a = std::clamp(pred / tau, -20.0f, 20.0f);
                const float b = std::clamp(target / tau, -20.0f, 20.0f);
                const float pv = 1.0f / (1.0f + std::exp(-a));
                const float py = 1.0f / (1.0f + std::exp(-b));
                const float l_wdl = 4.0f * tau * tau * (stable_softplus(a) - stable_softplus(b) - py * (a - b));
                const float g_wdl = 4.0f * tau * (pv - py);
                const float h_wdl = 4.0f * std::max(pv * (1.0f - pv), 1.0e-4f);

                out_loss = W * ((1.0f - awdl) * l_hub + awdl * l_wdl);
                out_g    = W * ((1.0f - awdl) * g_hub + awdl * g_wdl);
                out_h    = W * ((1.0f - awdl) * h_hub + awdl * h_wdl);
            };

            auto pcg_pair_eval = [pair_bounded, pair_delta, pair_over_eps, pair_tau, stable_softplus](
                                    float margin, float dy_target, float pw,
                                    float& out_loss, float& out_g, float& out_h) noexcept {
                if (pair_bounded) {
                    eval_bounded_pair_loss(margin, dy_target, pw, pair_delta, pair_over_eps, out_loss, out_g, out_h);
                    return;
                }
                const float z = -margin / pair_tau;
                const float zc = std::clamp(z, -20.0f, 20.0f);
                const float pr = 1.0f / (1.0f + std::exp(-zc));
                out_loss = pw * pair_tau * pair_tau * stable_softplus(z);
                out_g    = -pw * pair_tau * pr;
                out_h    = pw * std::max(pr * (1.0f - pr), 1.0e-4f);
            };

            static_assert(kNumPatterns % 8 == 0, "kNumPatterns must be a multiple of 8");
            auto predict_from_local = [&](const float* ws, const uint16_t local_c[kNumPatterns],
                                          uint8_t dp, uint8_t par = 0u, uint8_t pot = 32u, uint8_t est = 16u) noexcept -> float {
                float pred = ws[bias_off];
                if constexpr (kHasSurplus) pred += ws[bias_off + 1u + dp];
                if constexpr (kHasGlobalFeats) {
                    pred += ws[par_off + par] + ws[pot_off + pot] + ws[est_off + est];
                } else {
                    (void)par; (void)pot; (void)est;
                }
                const float* wc = ws + C_p;
                const uint32_t* pco = hmap.pat_canon_off.data();
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
                for (int p = 0; p < kNumPatterns; p += 8) {
                    s0 += wc[pco[p + 0] + local_c[p + 0]];
                    s1 += wc[pco[p + 1] + local_c[p + 1]];
                    s2 += wc[pco[p + 2] + local_c[p + 2]];
                    s3 += wc[pco[p + 3] + local_c[p + 3]];
                    s4 += wc[pco[p + 4] + local_c[p + 4]];
                    s5 += wc[pco[p + 5] + local_c[p + 5]];
                    s6 += wc[pco[p + 6] + local_c[p + 6]];
                    s7 += wc[pco[p + 7] + local_c[p + 7]];
                }
                pred += ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
                if (use_hier) {
                    for (size_t ap = 0u; ap < n_apats; ++ap) {
                        const uint8_t sp = hmap.active_parent_pats[ap].src_pat_idx;
                        const uint32_t cid = pco[sp] + local_c[sp];
                        pred += ws[hmap.child_to_parent[cid]];
                    }
                }
                return pred;
            };

            std::vector<float> w_vec(P_tot, 0.0f);
            std::vector<float> dw_vec(P_tot, 0.0f);
            std::vector<float> r_vec(P_tot, 0.0f);
            std::vector<float> z_vec(P_tot, 0.0f);
            std::vector<float> p_vec(P_tot, 0.0f);
            std::vector<float> Ap_vec(P_tot, 0.0f);
            std::vector<float> diag_full(P_tot, 0.0f);
            std::vector<float> diag_single_c(use_hier ? (static_cast<size_t>(n_stages) * C_c) : 0u, 0.0f);
            std::vector<float> h_arr(N_pcg, 0.0f);
            std::vector<float> h_pair_arr(N_pairs, 0.0f);

            // E19-A: Reusable thread-local Multi-Scale scratch buffers (0 per-iter heap allocs)
            std::vector<std::vector<float>> t_eff_buf(
                use_ms ? static_cast<size_t>(n_threads) : 0u,
                std::vector<float>(use_ms ? stride : 0u, 0.0f));
            std::vector<std::vector<float>> t_c6_buf1(
                use_ms ? static_cast<size_t>(n_threads) : 0u,
                std::vector<float>(use_ms ? (static_cast<size_t>(kNumCoarse) * active_len) : 0u, 0.0f));
            std::vector<std::vector<float>> t_c6_buf2(
                use_ms ? static_cast<size_t>(n_threads) : 0u,
                std::vector<float>(use_ms ? (static_cast<size_t>(kNumCoarse) * active_len) : 0u, 0.0f));
            std::vector<std::vector<float>> t_glob_buf1(
                use_ms ? static_cast<size_t>(n_threads) : 0u,
                std::vector<float>(use_ms ? active_len : 0u, 0.0f));
            std::vector<std::vector<float>> t_glob_buf2(
                use_ms ? static_cast<size_t>(n_threads) : 0u,
                std::vector<float>(use_ms ? active_len : 0u, 0.0f));
            std::vector<int> t_c6_lo(static_cast<size_t>(n_threads), kNumCoarse);
            std::vector<int> t_c6_hi(static_cast<size_t>(n_threads), -1);
            std::array<std::vector<int>, kNumCoarse> c6_owners{};
            if (use_ms) {
                for (int t = 0; t < n_threads; ++t) {
                    const int s0 = t_st_begin[static_cast<size_t>(t)];
                    const int s1 = t_st_end[static_cast<size_t>(t)];
                    if (s0 < s1) {
                        const int lo = s0 / 10;
                        const int hi = (s1 - 1) / 10;
                        t_c6_lo[static_cast<size_t>(t)] = lo;
                        t_c6_hi[static_cast<size_t>(t)] = hi;
                        for (int b = lo; b <= hi; ++b) {
                            c6_owners[static_cast<size_t>(b)].push_back(t);
                        }
                    }
                }
            }

            auto build_eff_stage = [&](const std::vector<float>& vec, int st, float* eff_out) noexcept -> const float* {
                const float* ws = vec.data() + static_cast<size_t>(st) * stride;
                if (!use_ms) return ws;
                const float* wc6  = vec.data() + static_cast<size_t>(n_stages + (st / 10)) * stride;
                const float* wglb = vec.data() + static_cast<size_t>(glob_blk) * stride;
                for (size_t j = 0u; j < active_len; ++j) {
                    eff_out[j] = ws[j] + wc6[j] + wglb[j];
                }
                for (size_t j = active_len; j < stride; ++j) {
                    eff_out[j] = ws[j];
                }
                return eff_out;
            };

            HierPrecond precond{};
            precond.init(n_stages, C_p, C_c, stride, lameven_p,
                         total_blocks, cfg.pcg_child_thomas, &lameven_c);

            std::printf("HierPCG Config: %s ChildThomas=%d BoundedPair=%d C_p=%zu C_c=%zu blocks=%d samples=%zu pairs=%zu\n",
                        use_ms ? "MultiScale(G1+C6+F60)" : "SingleScale",
                        precond.use_child_thomas ? 1 : 0,
                        pair_bounded ? 1 : 0,
                        C_p, C_c, total_blocks, N_pcg, N_pairs);

            auto eval_objective = [&](const std::vector<float>& wv) -> double {
                std::vector<double> t_obj(static_cast<size_t>(n_threads), 0.0);
                run_stage_parallel([&](int tid, int s0, int s1) {
                    double acc = 0.0;
                    float* eff_b = use_ms ? t_eff_buf[static_cast<size_t>(tid)].data() : nullptr;
                    for (int st = s0; st < s1; ++st) {
                        const float* ws  = wv.data() + static_cast<size_t>(st) * stride;
                        const float* wes = build_eff_stage(wv, st, eff_b);
                        const size_t b0 = stage_off[static_cast<size_t>(st)];
                        const size_t b1 = stage_off[static_cast<size_t>(st + 1)];
                        for (size_t i = b0; i < b1; ++i) {
                            const auto& cs = samples[i];
                            const float pred = predict_from_local(wes, cs.local_canon, cs.disc_p, cs.parity_idx, cs.potmob_idx, cs.estab_idx);
                            float li = 0.0f, gi = 0.0f, hi = 0.0f;
                            pcg_sample_eval(pred, cs.target, cs.base_weight, (cs.is_endgame & 1u) != 0u, li, gi, hi);
                            acc += static_cast<double>(li);
                        }
                        // Convex PairRank objective
                        const size_t pb0 = pair_stage_off[static_cast<size_t>(st)];
                        const size_t pb1 = pair_stage_off[static_cast<size_t>(st + 1)];
                        for (size_t k = pb0; k < pb1; ++k) {
                            const auto& cp = pairs_pcg[k];
                            const float p0 = predict_from_local(wes, cp.local_canon[0], cp.dp[0], cp.par[0], cp.pot[0], cp.est[0]);
                            const float p1 = predict_from_local(wes, cp.local_canon[1], cp.dp[1], cp.par[1], cp.pot[1], cp.est[1]);
                            const float margin = static_cast<float>(cp.sgn[0]) * p0 - static_cast<float>(cp.sgn[1]) * p1;
                            float lp = 0.0f, gp = 0.0f, hp = 0.0f;
                            pcg_pair_eval(margin, cp.dy_target, cp.weight, lp, gp, hp);
                            acc += static_cast<double>(lp);
                        }
                        // Fine-60 regularization energy
                        double reg = 0.5 * static_cast<double>(kBiasL2) * static_cast<double>(ws[bias_off]) * static_cast<double>(ws[bias_off]);
                        const float* ws_p2 = (st + 2 < n_stages) ? (wv.data() + static_cast<size_t>(st + 2) * stride) : nullptr;
                        const float* ws_p1 = (st + 1 < n_stages) ? (wv.data() + static_cast<size_t>(st + 1) * stride) : nullptr;
                        const float l_odd = (st + 1 < n_stages) ? lamodd_edge[static_cast<size_t>(st)] : 0.0f;
                        for (size_t p = 0u; p < C_p; ++p) {
                            const float vp = ws[p];
                            reg += 0.5 * static_cast<double>(lam0_p) * static_cast<double>(vp) * static_cast<double>(vp);
                            if (ws_p2) {
                                const float d2 = ws_p2[p] - vp;
                                reg += 0.5 * static_cast<double>(lameven_p) * static_cast<double>(d2) * static_cast<double>(d2);
                            }
                            if (ws_p1) {
                                const float d1 = ws_p1[p] - vp;
                                reg += 0.5 * static_cast<double>(l_odd) * static_cast<double>(d1) * static_cast<double>(d1);
                            }
                        }
                        for (size_t c = 0u; c < C_c; ++c) {
                            const size_t j = C_p + c;
                            const float vj = ws[j];
                            reg += 0.5 * static_cast<double>(lam0_c[c]) * static_cast<double>(vj) * static_cast<double>(vj);
                            if (ws_p2) {
                                const float d2 = ws_p2[j] - vj;
                                reg += 0.5 * static_cast<double>(lameven_c[c]) * static_cast<double>(d2) * static_cast<double>(d2);
                            }
                            if (ws_p1) {
                                const float d1 = ws_p1[j] - vj;
                                reg += 0.5 * static_cast<double>(l_odd) * static_cast<double>(d1) * static_cast<double>(d1);
                            }
                        }
                        if constexpr (kHasSurplus) {
                            for (size_t k = 0u; k < S_tail; ++k) {
                                const size_t j = bias_off + 1u + k;
                                const float vj = ws[j];
                                reg += 0.5 * static_cast<double>(s_l2) * static_cast<double>(vj) * static_cast<double>(vj);
                                if (ws_p2) {
                                    const float d2 = ws_p2[j] - vj;
                                    reg += 0.5 * static_cast<double>(s_le) * static_cast<double>(d2) * static_cast<double>(d2);
                                }
                                if (ws_p1) {
                                    const float d1 = ws_p1[j] - vj;
                                    reg += 0.5 * static_cast<double>(l_odd) * static_cast<double>(d1) * static_cast<double>(d1);
                                }
                            }
                        }
                        acc += reg;
                    }
                    t_obj[static_cast<size_t>(tid)] = acc;
                });
                double total = 0.0;
                for (double v : t_obj) total += v;

                // Coarse-6 & Global-1 regularization energy (exact match to build_rhs_and_diag and Ap)
                if (use_ms) {
                    double ms_reg = 0.0;
                    for (int b = 0; b < kNumCoarse; ++b) {
                        const float* wb   = wv.data() + static_cast<size_t>(n_stages + b) * stride;
                        const float* wb_p = (b + 1 < kNumCoarse) ? (wv.data() + static_cast<size_t>(n_stages + b + 1) * stride) : nullptr;
                        for (size_t p = 0u; p < C_p; ++p) {
                            const float vp = wb[p];
                            ms_reg += 0.5 * static_cast<double>(lam0_c6_p) * static_cast<double>(vp) * static_cast<double>(vp);
                            if (wb_p) {
                                const float d = wb_p[p] - vp;
                                ms_reg += 0.5 * static_cast<double>(lam_c6_adj) * static_cast<double>(d) * static_cast<double>(d);
                            }
                        }
                        for (size_t c = 0u; c < C_c; ++c) {
                            const size_t j = C_p + c;
                            const float vj = wb[j];
                            const float l0 = (hmap.canon_is_large[c] != 0u) ? lam0_c6_c : lam0_c6_s;
                            ms_reg += 0.5 * static_cast<double>(l0) * static_cast<double>(vj) * static_cast<double>(vj);
                            if (wb_p) {
                                const float d = wb_p[j] - vj;
                                ms_reg += 0.5 * static_cast<double>(lam_c6_adj) * static_cast<double>(d) * static_cast<double>(d);
                            }
                        }
                    }
                    const float* wg = wv.data() + static_cast<size_t>(glob_blk) * stride;
                    for (size_t p = 0u; p < C_p; ++p) {
                        const float vp = wg[p];
                        ms_reg += 0.5 * static_cast<double>(lam0_glob_p) * static_cast<double>(vp) * static_cast<double>(vp);
                    }
                    for (size_t c = 0u; c < C_c; ++c) {
                        const size_t j = C_p + c;
                        const float vj = wg[j];
                        const float l0 = (hmap.canon_is_large[c] != 0u) ? lam0_glob_c : lam0_glob_s;
                        ms_reg += 0.5 * static_cast<double>(l0) * static_cast<double>(vj) * static_cast<double>(vj);
                    }
                    total += ms_reg;
                }
                return total;
            };

            auto predict_from_raw = [&](const float* ws, const uint16_t eff[kNumPatterns], int dp,
                                        uint8_t par = 0u, uint8_t pot = 32u, uint8_t est = 16u) noexcept -> float {
                float pred = ws[bias_off];
                if constexpr (kHasSurplus) pred += ws[bias_off + 1u + static_cast<size_t>(dp)];
                if constexpr (kHasGlobalFeats) {
                    pred += ws[par_off + kParityCanon[par & 15u]] + ws[pot_off + pot] + ws[est_off + est];
                } else {
                    (void)par; (void)pot; (void)est;
                }
                const float* wc = ws + C_p;
                for (int p = 0; p < kNumPatterns; ++p) {
                    pred += wc[hmap.raw_to_canon[tbl.w_off[static_cast<size_t>(p)] + eff[p]]];
                }
                if (use_hier) {
                    for (size_t ap = 0u; ap < n_apats; ++ap) {
                        const uint8_t sp = hmap.active_parent_pats[ap].src_pat_idx;
                        const uint32_t cid = hmap.raw_to_canon[tbl.w_off[sp] + eff[sp]];
                        pred += ws[hmap.child_to_parent[cid]];
                    }
                }
                return pred;
            };

            auto eval_val_pcg = [&](const std::vector<float>& wv,
                                    double& out_mae, double& out_close_mae,
                                    double& out_mid20_30, double& out_val_slope,
                                    double& out_pair_acc) {
                struct PcgValAcc {
                    double sum_abs = 0.0, close_abs = 0.0, mid_abs = 0.0;
                    double sum_y = 0.0, sum_p = 0.0, sum_yp = 0.0, sum_pp = 0.0;
                    uint64_t n_all = 0u, n_close = 0u, n_mid = 0u;
                    uint64_t p_ok = 0u, p_tot = 0u;
                };
                std::vector<PcgValAcc> t_acc(static_cast<size_t>(n_threads));
                const size_t vc_n = val_cache.size();
                const size_t pcg_vp_lim = std::min<size_t>(val_pair_cache.size(), 4000u);
                trainer_pool->run([&](int tid) {
                    auto& acc = t_acc[static_cast<size_t>(tid)];
                    const size_t i0 = (vc_n * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                    const size_t i1 = (vc_n * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                    for (size_t i = i0; i < i1; ++i) {
                        const auto& vc = val_cache[i];
                        const int st_id = static_cast<int>(vc.stage);
                        const float* ws = wv.data() + static_cast<size_t>(st_id) * stride;
                        float pred = predict_from_raw(ws, vc.eff, vc.dp, vc.pmask, vc.pot_i, vc.stab_i);
                        if (use_ms) {
                            const float* wc6  = wv.data() + static_cast<size_t>(n_stages + (st_id / 10)) * stride;
                            const float* wglb = wv.data() + static_cast<size_t>(glob_blk) * stride;
                            for (int p = 0; p < kNumPatterns; ++p) {
                                const uint32_t cid = hmap.raw_to_canon[tbl.w_off[static_cast<size_t>(p)] + vc.eff[p]];
                                pred += wc6[C_p + cid] + wglb[C_p + cid];
                            }
                            if (use_hier) {
                                for (size_t ap = 0u; ap < n_apats; ++ap) {
                                    const uint8_t sp = hmap.active_parent_pats[ap].src_pat_idx;
                                    const uint32_t cid = hmap.raw_to_canon[tbl.w_off[sp] + vc.eff[sp]];
                                    const uint16_t pid = hmap.child_to_parent[cid];
                                    pred += wc6[pid] + wglb[pid];
                                }
                            }
                        }
                        const double pd  = static_cast<double>(pred);
                        const double err = std::abs(pd - vc.target);
                        acc.sum_abs += err;
                        acc.sum_y   += vc.target;
                        acc.sum_p   += pd;
                        acc.sum_yp  += vc.target * pd;
                        acc.sum_pp  += pd * pd;
                        ++acc.n_all;
                        if (vc.ply >= 30u && vc.ply <= 39u) {
                            acc.mid_abs += err;
                            ++acc.n_mid;
                        }
                        if (vc.is_close) {
                            acc.close_abs += err;
                            ++acc.n_close;
                        }
                    }
                    const size_t p0 = (pcg_vp_lim * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                    const size_t p1 = (pcg_vp_lim * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                    for (size_t i = p0; i < p1; ++i) {
                        const auto& vp = val_pair_cache[i];
                        const int st_id = static_cast<int>(vp.stage);
                        const float* ws = wv.data() + static_cast<size_t>(st_id) * stride;
                        float p1v = predict_from_raw(ws, vp.e1, vp.dp1, vp.pm1, vp.po1, vp.es1);
                        float p2v = predict_from_raw(ws, vp.e2, vp.dp2, vp.pm2, vp.po2, vp.es2);
                        if (use_ms) {
                            const float* wc6  = wv.data() + static_cast<size_t>(n_stages + (st_id / 10)) * stride;
                            const float* wglb = wv.data() + static_cast<size_t>(glob_blk) * stride;
                            for (int p = 0; p < kNumPatterns; ++p) {
                                const uint32_t c1 = hmap.raw_to_canon[tbl.w_off[static_cast<size_t>(p)] + vp.e1[p]];
                                const uint32_t c2 = hmap.raw_to_canon[tbl.w_off[static_cast<size_t>(p)] + vp.e2[p]];
                                p1v += wc6[C_p + c1] + wglb[C_p + c1];
                                p2v += wc6[C_p + c2] + wglb[C_p + c2];
                            }
                            if (use_hier) {
                                for (size_t ap = 0u; ap < n_apats; ++ap) {
                                    const uint8_t sp = hmap.active_parent_pats[ap].src_pat_idx;
                                    const uint16_t pid1 = hmap.child_to_parent[hmap.raw_to_canon[tbl.w_off[sp] + vp.e1[sp]]];
                                    const uint16_t pid2 = hmap.child_to_parent[hmap.raw_to_canon[tbl.w_off[sp] + vp.e2[sp]]];
                                    p1v += wc6[pid1] + wglb[pid1];
                                    p2v += wc6[pid2] + wglb[pid2];
                                }
                            }
                        }
                        const double dv = static_cast<double>(vp.sg1) * static_cast<double>(p1v)
                                        - static_cast<double>(vp.sg2) * static_cast<double>(p2v);
                        if ((vp.cmp > 0 && dv > 0.0) || (vp.cmp < 0 && dv < 0.0)) ++acc.p_ok;
                        ++acc.p_tot;
                    }
                });

                double sum_abs = 0.0, close_abs = 0.0, mid_abs = 0.0;
                double sum_y = 0.0, sum_p = 0.0, sum_yp = 0.0, sum_pp = 0.0;
                uint64_t n_all = 0u, n_close = 0u, n_mid = 0u, p_ok = 0u, p_tot = 0u;
                for (int t = 0; t < n_threads; ++t) {
                    const auto& acc = t_acc[static_cast<size_t>(t)];
                    sum_abs   += acc.sum_abs;
                    close_abs += acc.close_abs;
                    mid_abs   += acc.mid_abs;
                    sum_y     += acc.sum_y;
                    sum_p     += acc.sum_p;
                    sum_yp    += acc.sum_yp;
                    sum_pp    += acc.sum_pp;
                    n_all     += acc.n_all;
                    n_close   += acc.n_close;
                    n_mid     += acc.n_mid;
                    p_ok      += acc.p_ok;
                    p_tot     += acc.p_tot;
                }
                out_mae       = n_all   ? (sum_abs / static_cast<double>(n_all))     : 0.0;
                out_close_mae = n_close ? (close_abs / static_cast<double>(n_close)) : out_mae;
                out_mid20_30  = n_mid   ? (mid_abs / static_cast<double>(n_mid))     : out_mae;
                if (n_all > 0u) {
                    const double inv_n  = 1.0 / static_cast<double>(n_all);
                    const double mean_y = sum_y * inv_n;
                    const double mean_p = sum_p * inv_n;
                    const double cov_yp = sum_yp * inv_n - mean_y * mean_p;
                    const double var_p  = sum_pp * inv_n - mean_p * mean_p;
                    out_val_slope = (var_p > 1.0e-9) ? (cov_yp / var_p) : 0.0;
                } else {
                    out_val_slope = 0.0;
                }
                out_pair_acc  = p_tot   ? (static_cast<double>(p_ok) / static_cast<double>(p_tot)) : 0.0;
            };

            const int n_outer = std::max(1, cfg.pcg_outer);
            const int n_inner = std::max(1, cfg.pcg_inner);
            double cur_obj = eval_objective(w_vec);
            rep.pcg_loss_initial = cur_obj;

            for (int outer = 0; outer < n_outer; ++outer) {
                const auto ot0 = std::chrono::steady_clock::now();
                const bool l2_warmstart = (outer == 0);

                // 1. Assemble rhs = -(J^T grad_data + J^T grad_pair + L_reg w), diag_full, diag_single_c, h_arr, h_pair_arr
                run_stage_parallel([&](int tid, int s0, int s1) {
                    uint32_t c_ids[kNumPatterns];
                    uint16_t p_ids[kNumPatterns];
                    std::pair<uint32_t, int8_t> pr_c[2 * kNumPatterns];
                    std::pair<uint16_t, int8_t> pr_p[2 * kNumPatterns];
                    float* eff_b   = use_ms ? t_eff_buf[static_cast<size_t>(tid)].data() : nullptr;
                    float* tc6_r   = use_ms ? t_c6_buf1[static_cast<size_t>(tid)].data() : nullptr;
                    float* tc6_d   = use_ms ? t_c6_buf2[static_cast<size_t>(tid)].data() : nullptr;
                    float* tglb_r  = use_ms ? t_glob_buf1[static_cast<size_t>(tid)].data() : nullptr;
                    float* tglb_d  = use_ms ? t_glob_buf2[static_cast<size_t>(tid)].data() : nullptr;
                    if (use_ms) {
                        const int c6_lo = t_c6_lo[static_cast<size_t>(tid)];
                        const int c6_hi = t_c6_hi[static_cast<size_t>(tid)];
                        if (c6_lo <= c6_hi) {
                            const size_t c6_beg = static_cast<size_t>(c6_lo) * active_len;
                            const size_t c6_end = static_cast<size_t>(c6_hi + 1) * active_len;
                            std::fill(tc6_r + c6_beg, tc6_r + c6_end, 0.0f);
                            std::fill(tc6_d + c6_beg, tc6_d + c6_end, 0.0f);
                        }
                        std::fill(tglb_r, tglb_r + active_len, 0.0f);
                        std::fill(tglb_d, tglb_d + active_len, 0.0f);
                    }

                    for (int st = s0; st < s1; ++st) {
                        const float* ws  = w_vec.data() + static_cast<size_t>(st) * stride;
                        const float* wes = build_eff_stage(w_vec, st, eff_b);
                        float* rs       = r_vec.data() + static_cast<size_t>(st) * stride;
                        float* df       = diag_full.data() + static_cast<size_t>(st) * stride;
                        float* dsc      = use_hier ? (diag_single_c.data() + static_cast<size_t>(st) * C_c) : nullptr;
                        std::fill(rs, rs + stride, 0.0f);
                        std::fill(df, df + stride, 0.0f);
                        if (dsc) std::fill(dsc, dsc + C_c, 0.0f);

                        // 1a. Single-sample contributions
                        const size_t b0 = stage_off[static_cast<size_t>(st)];
                        const size_t b1 = stage_off[static_cast<size_t>(st + 1)];
                        for (size_t i = b0; i < b1; ++i) {
                            const auto& cs = samples[i];
                            float pred = wes[bias_off];
                            if constexpr (kHasSurplus) pred += wes[bias_off + 1u + cs.disc_p];
                            if constexpr (kHasGlobalFeats) {
                                pred += wes[par_off + cs.parity_idx] + wes[pot_off + cs.potmob_idx] + wes[est_off + cs.estab_idx];
                            }
                            const float* wc = wes + C_p;
                            const uint32_t* pco = hmap.pat_canon_off.data();
                            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
                            for (int p = 0; p < kNumPatterns; p += 8) {
                                const uint32_t id0 = pco[p + 0] + cs.local_canon[p + 0];
                                const uint32_t id1 = pco[p + 1] + cs.local_canon[p + 1];
                                const uint32_t id2 = pco[p + 2] + cs.local_canon[p + 2];
                                const uint32_t id3 = pco[p + 3] + cs.local_canon[p + 3];
                                const uint32_t id4 = pco[p + 4] + cs.local_canon[p + 4];
                                const uint32_t id5 = pco[p + 5] + cs.local_canon[p + 5];
                                const uint32_t id6 = pco[p + 6] + cs.local_canon[p + 6];
                                const uint32_t id7 = pco[p + 7] + cs.local_canon[p + 7];
                                c_ids[p + 0] = id0; c_ids[p + 1] = id1; c_ids[p + 2] = id2; c_ids[p + 3] = id3;
                                c_ids[p + 4] = id4; c_ids[p + 5] = id5; c_ids[p + 6] = id6; c_ids[p + 7] = id7;
                                s0 += wc[id0]; s1 += wc[id1]; s2 += wc[id2]; s3 += wc[id3];
                                s4 += wc[id4]; s5 += wc[id5]; s6 += wc[id6]; s7 += wc[id7];
                            }
                            pred += ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
                            if (use_hier) {
                                for (size_t ap = 0u; ap < n_apats; ++ap) {
                                    const uint8_t sp = hmap.active_parent_pats[ap].src_pat_idx;
                                    const uint16_t pid = hmap.child_to_parent[c_ids[sp]];
                                    p_ids[ap] = pid;
                                    pred += wes[pid];
                                }
                            }

                            float li = 0.0f, gi = 0.0f, hi = 0.0f;
                            if (l2_warmstart) {
                                float u = 1.0f;
                                if (use_close_w) {
                                    const float y_scaled = cs.target / 15.0f;
                                    u = std::max(0.15f, 1.0f / (1.0f + y_scaled * y_scaled));
                                }
                                const float W = cs.base_weight * u;
                                gi = W * (pred - cs.target);
                                hi = W;
                            } else {
                                pcg_sample_eval(pred, cs.target, cs.base_weight, (cs.is_endgame & 1u) != 0u, li, gi, hi);
                            }
                            h_arr[i] = hi;

                            float* rsc = rs + C_p;
                            for (int p = 0; p < kNumPatterns; ++p) rsc[c_ids[p]] -= gi;
                            if (use_hier) {
                                for (size_t ap = 0u; ap < n_apats; ++ap) rs[p_ids[ap]] -= gi;
                            }
                            rs[bias_off] -= gi;
                            if constexpr (kHasSurplus) rs[bias_off + 1u + cs.disc_p] -= gi;
                            if constexpr (kHasGlobalFeats) {
                                rs[par_off + cs.parity_idx] -= gi;
                                rs[pot_off + cs.potmob_idx] -= gi;
                                rs[est_off + cs.estab_idx]  -= gi;
                            }

                            // Exact multiplicity m_{i,j}^2 within disjoint per-type spans (sort-free)
                            float* dfc = df + C_p;
                            for (int tid_t = 0; tid_t < kNumTypes; ++tid_t) {
                                const int p0 = type_pat_off[static_cast<size_t>(tid_t)];
                                const int p1 = type_pat_off[static_cast<size_t>(tid_t + 1)];
                                const int len = p1 - p0;
                                if (len == 2) {
                                    const uint32_t a = c_ids[p0], b = c_ids[p0 + 1];
                                    if (a == b) {
                                        const float add = 4.0f * hi;
                                        dfc[a] += add;
                                        if (dsc) dsc[a] += add;
                                    } else {
                                        dfc[a] += hi; dfc[b] += hi;
                                        if (dsc) { dsc[a] += hi; dsc[b] += hi; }
                                    }
                                } else {
                                    uint16_t done = 0u;
                                    for (int a = 0; a < len; ++a) {
                                        if ((done >> a) & 1u) continue;
                                        const uint32_t id = c_ids[p0 + a];
                                        int m = 1;
                                        for (int b = a + 1; b < len; ++b) {
                                            if (c_ids[p0 + b] == id) {
                                                done |= static_cast<uint16_t>(1u << b);
                                                ++m;
                                            }
                                        }
                                        const float add = hi * static_cast<float>(m * m);
                                        dfc[id] += add;
                                        if (dsc) dsc[id] += add;
                                    }
                                }
                            }
                            if (use_hier) {
                                const size_t n_pt = ptype_apat_off.size() > 0u ? (ptype_apat_off.size() - 1u) : 0u;
                                for (size_t pt = 0u; pt < n_pt; ++pt) {
                                    const size_t a0 = ptype_apat_off[pt];
                                    const size_t a1 = ptype_apat_off[pt + 1u];
                                    const size_t len = a1 - a0;
                                    uint16_t done = 0u;
                                    for (size_t a = 0u; a < len; ++a) {
                                        if ((done >> a) & 1u) continue;
                                        const uint16_t id = p_ids[a0 + a];
                                        int m = 1;
                                        for (size_t b = a + 1u; b < len; ++b) {
                                            if (p_ids[a0 + b] == id) {
                                                done |= static_cast<uint16_t>(1u << b);
                                                ++m;
                                            }
                                        }
                                        df[id] += hi * static_cast<float>(m * m);
                                    }
                                }
                            }
                            df[bias_off] += hi;
                            if constexpr (kHasSurplus) df[bias_off + 1u + cs.disc_p] += hi;
                            if constexpr (kHasGlobalFeats) {
                                df[par_off + cs.parity_idx] += hi;
                                df[pot_off + cs.potmob_idx] += hi;
                                df[est_off + cs.estab_idx]  += hi;
                            }
                        }

                        // 1b. Convex PairRank contributions (active for outer >= 1)
                        if (!l2_warmstart) {
                            const size_t pb0 = pair_stage_off[static_cast<size_t>(st)];
                            const size_t pb1 = pair_stage_off[static_cast<size_t>(st + 1)];
                            float* rsc = rs + C_p;
                            float* dfc = df + C_p;
                            for (size_t k = pb0; k < pb1; ++k) {
                                const auto& cp = pairs_pcg[k];
                                const float p0 = predict_from_local(wes, cp.local_canon[0], cp.dp[0], cp.par[0], cp.pot[0], cp.est[0]);
                                const float p1 = predict_from_local(wes, cp.local_canon[1], cp.dp[1], cp.par[1], cp.pot[1], cp.est[1]);
                                const float margin = static_cast<float>(cp.sgn[0]) * p0 - static_cast<float>(cp.sgn[1]) * p1;
                                float lp = 0.0f, gp = 0.0f, hp = 0.0f;
                                pcg_pair_eval(margin, cp.dy_target, cp.weight, lp, gp, hp);
                                h_pair_arr[k] = hp;

                                const float g0 = gp * static_cast<float>(cp.sgn[0]);
                                const float g1 = -gp * static_cast<float>(cp.sgn[1]);
                                const int8_t c0 = cp.sgn[0];
                                const int8_t c1 = static_cast<int8_t>(-cp.sgn[1]);

                                for (int p = 0; p < kNumPatterns; ++p) {
                                    const uint32_t cid0 = hmap.pat_canon_off[static_cast<size_t>(p)] + cp.local_canon[0][p];
                                    const uint32_t cid1 = hmap.pat_canon_off[static_cast<size_t>(p)] + cp.local_canon[1][p];
                                    rsc[cid0] -= g0;
                                    rsc[cid1] -= g1;
                                    pr_c[2 * p]     = {cid0, c0};
                                    pr_c[2 * p + 1] = {cid1, c1};
                                }
                                for (int tid_t = 0; tid_t < kNumTypes; ++tid_t) {
                                    const int s0 = 2 * type_pat_off[static_cast<size_t>(tid_t)];
                                    const int s1 = 2 * type_pat_off[static_cast<size_t>(tid_t + 1)];
                                    const int len = s1 - s0;
                                    uint16_t done = 0u;
                                    for (int a = 0; a < len; ++a) {
                                        if ((done >> a) & 1u) continue;
                                        const uint32_t id = pr_c[s0 + a].first;
                                        int dc = pr_c[s0 + a].second;
                                        for (int b = a + 1; b < len; ++b) {
                                            if (pr_c[s0 + b].first == id) {
                                                done |= static_cast<uint16_t>(1u << b);
                                                dc += pr_c[s0 + b].second;
                                            }
                                        }
                                        if (dc != 0) dfc[id] += hp * static_cast<float>(dc * dc);
                                    }
                                }

                                if (use_hier) {
                                    for (size_t ap = 0u; ap < n_apats; ++ap) {
                                        const uint8_t sp = hmap.active_parent_pats[ap].src_pat_idx;
                                        const uint16_t pid0 = hmap.child_to_parent[hmap.pat_canon_off[sp] + cp.local_canon[0][sp]];
                                        const uint16_t pid1 = hmap.child_to_parent[hmap.pat_canon_off[sp] + cp.local_canon[1][sp]];
                                        rs[pid0] -= g0;
                                        rs[pid1] -= g1;
                                        pr_p[2 * ap]     = {pid0, c0};
                                        pr_p[2 * ap + 1] = {pid1, c1};
                                    }
                                    const size_t n_pt = ptype_apat_off.size() > 0u ? (ptype_apat_off.size() - 1u) : 0u;
                                    for (size_t pt = 0u; pt < n_pt; ++pt) {
                                        const size_t s0 = 2u * ptype_apat_off[pt];
                                        const size_t s1 = 2u * ptype_apat_off[pt + 1u];
                                        const size_t len = s1 - s0;
                                        uint16_t done = 0u;
                                        for (size_t a = 0u; a < len; ++a) {
                                            if ((done >> a) & 1u) continue;
                                            const uint16_t id = pr_p[s0 + a].first;
                                            int dc = pr_p[s0 + a].second;
                                            for (size_t b = a + 1u; b < len; ++b) {
                                                if (pr_p[s0 + b].first == id) {
                                                    done |= static_cast<uint16_t>(1u << b);
                                                    dc += pr_p[s0 + b].second;
                                                }
                                            }
                                            if (dc != 0) df[id] += hp * static_cast<float>(dc * dc);
                                        }
                                    }
                                }

                                const int dc_b = static_cast<int>(c0) + static_cast<int>(c1);
                                if (dc_b != 0) {
                                    rs[bias_off] -= (g0 + g1);
                                    df[bias_off] += hp * static_cast<float>(dc_b * dc_b);
                                }
                                if constexpr (kHasSurplus) {
                                    rs[bias_off + 1u + cp.dp[0]] -= g0;
                                    rs[bias_off + 1u + cp.dp[1]] -= g1;
                                    if (cp.dp[0] == cp.dp[1]) {
                                        if (dc_b != 0) df[bias_off + 1u + cp.dp[0]] += hp * static_cast<float>(dc_b * dc_b);
                                    } else {
                                        df[bias_off + 1u + cp.dp[0]] += hp;
                                        df[bias_off + 1u + cp.dp[1]] += hp;
                                    }
                                }
                                if constexpr (kHasGlobalFeats) {
                                    auto add_pr_slot = [&](size_t base_off, uint8_t i0, uint8_t i1) {
                                        rs[base_off + i0] -= g0;
                                        rs[base_off + i1] -= g1;
                                        if (i0 == i1) {
                                            if (dc_b != 0) df[base_off + i0] += hp * static_cast<float>(dc_b * dc_b);
                                        } else {
                                            df[base_off + i0] += hp;
                                            df[base_off + i1] += hp;
                                        }
                                    };
                                    add_pr_slot(par_off, cp.par[0], cp.par[1]);
                                    add_pr_slot(pot_off, cp.pot[0], cp.pot[1]);
                                    add_pr_slot(est_off, cp.est[0], cp.est[1]);
                                }
                            }
                        }

                        // E19-A: J^T data aggregation into Coarse-6 & Global-1 BEFORE Fine-60 regularization
                        if (use_ms) {
                            float* c6r = tc6_r + static_cast<size_t>(st / 10) * active_len;
                            float* c6d = tc6_d + static_cast<size_t>(st / 10) * active_len;
                            for (size_t j = 0u; j < active_len; ++j) {
                                c6r[j]    += rs[j];
                                c6d[j]    += df[j];
                                tglb_r[j] += rs[j];
                                tglb_d[j] += df[j];
                            }
                        }

                        // 1c. Add -L_reg * w to rhs and L_reg diagonal to diag_full
                        const float* w_m2 = (st >= 2) ? (w_vec.data() + static_cast<size_t>(st - 2) * stride) : nullptr;
                        const float* w_p2 = (st + 2 < n_stages) ? (w_vec.data() + static_cast<size_t>(st + 2) * stride) : nullptr;
                        const float* w_m1 = (st >= 1) ? (w_vec.data() + static_cast<size_t>(st - 1) * stride) : nullptr;
                        const float* w_p1 = (st + 1 < n_stages) ? (w_vec.data() + static_cast<size_t>(st + 1) * stride) : nullptr;
                        const float deg_even = (w_m2 ? 1.0f : 0.0f) + (w_p2 ? 1.0f : 0.0f);
                        const float l_m1     = w_m1 ? lamodd_edge[static_cast<size_t>(st - 1)] : 0.0f;
                        const float l_p1     = w_p1 ? lamodd_edge[static_cast<size_t>(st)] : 0.0f;
                        const float deg_odd  = l_m1 + l_p1;

                        for (size_t p = 0u; p < C_p; ++p) {
                            const float vp = ws[p];
                            float reg_g = lam0_p * vp;
                            if (w_m2) reg_g += lameven_p * (vp - w_m2[p]);
                            if (w_p2) reg_g += lameven_p * (vp - w_p2[p]);
                            if (w_m1) reg_g += l_m1 * (vp - w_m1[p]);
                            if (w_p1) reg_g += l_p1 * (vp - w_p1[p]);
                            rs[p] -= reg_g;
                            df[p] += lam0_p + deg_even * lameven_p + deg_odd;
                        }
                        for (size_t c = 0u; c < C_c; ++c) {
                            const size_t j = C_p + c;
                            const float vj = ws[j];
                            float reg_g = lam0_c[c] * vj;
                            const float le = lameven_c[c];
                            if (w_m2) reg_g += le * (vj - w_m2[j]);
                            if (w_p2) reg_g += le * (vj - w_p2[j]);
                            if (w_m1) reg_g += l_m1 * (vj - w_m1[j]);
                            if (w_p1) reg_g += l_p1 * (vj - w_p1[j]);
                            rs[j] -= reg_g;
                            df[j] += lam0_c[c] + deg_even * le + deg_odd;
                        }
                        rs[bias_off] -= kBiasL2 * ws[bias_off];
                        df[bias_off] += kBiasL2;
                        if constexpr (kHasSurplus) {
                            for (size_t k = 0u; k < S_tail; ++k) {
                                const size_t j = bias_off + 1u + k;
                                const float vj = ws[j];
                                float reg_g = s_l2 * vj;
                                if (w_m2) reg_g += s_le * (vj - w_m2[j]);
                                if (w_p2) reg_g += s_le * (vj - w_p2[j]);
                                if (w_m1) reg_g += l_m1 * (vj - w_m1[j]);
                                if (w_p1) reg_g += l_p1 * (vj - w_p1[j]);
                                rs[j] -= reg_g;
                                df[j] += s_l2 + deg_even * s_le + deg_odd;
                            }
                        }
                    }
                });

                // 1d. E19-A: Parallel reduce thread-local Coarse-6 & Global-1 RHS/diag + regularization
                if (use_ms) {
                    run_ms_elem_parallel([&](int /*tid*/, size_t j0, size_t j1) {
                        const size_t p_end = std::min(j1, C_p);
                        const size_t c_beg = (j0 > C_p) ? (j0 - C_p) : 0u;
                        const size_t c_end = (j1 > C_p) ? (j1 - C_p) : 0u;
                        for (int b = 0; b < kNumCoarse; ++b) {
                            float* rs = r_vec.data() + static_cast<size_t>(n_stages + b) * stride;
                            float* df = diag_full.data() + static_cast<size_t>(n_stages + b) * stride;
                            const auto& owners = c6_owners[static_cast<size_t>(b)];
                            if (owners.empty()) {
                                for (size_t j = j0; j < j1; ++j) { rs[j] = 0.0f; df[j] = 0.0f; }
                            } else {
                                const int t0 = owners[0];
                                const float* sr0 = t_c6_buf1[static_cast<size_t>(t0)].data() + static_cast<size_t>(b) * active_len;
                                const float* sd0 = t_c6_buf2[static_cast<size_t>(t0)].data() + static_cast<size_t>(b) * active_len;
                                for (size_t j = j0; j < j1; ++j) { rs[j] = sr0[j]; df[j] = sd0[j]; }
                                for (size_t oi = 1u; oi < owners.size(); ++oi) {
                                    const int t = owners[oi];
                                    const float* sr = t_c6_buf1[static_cast<size_t>(t)].data() + static_cast<size_t>(b) * active_len;
                                    const float* sd = t_c6_buf2[static_cast<size_t>(t)].data() + static_cast<size_t>(b) * active_len;
                                    for (size_t j = j0; j < j1; ++j) { rs[j] += sr[j]; df[j] += sd[j]; }
                                }
                            }
                            const float* wb   = w_vec.data() + static_cast<size_t>(n_stages + b) * stride;
                            const float* wb_m = (b > 0) ? (w_vec.data() + static_cast<size_t>(n_stages + b - 1) * stride) : nullptr;
                            const float* wb_p = (b + 1 < kNumCoarse) ? (w_vec.data() + static_cast<size_t>(n_stages + b + 1) * stride) : nullptr;
                            const float deg_adj = (wb_m ? 1.0f : 0.0f) + (wb_p ? 1.0f : 0.0f);
                            for (size_t p = j0; p < p_end; ++p) {
                                const float vp = wb[p];
                                float rg = lam0_c6_p * vp;
                                if (wb_m) rg += lam_c6_adj * (vp - wb_m[p]);
                                if (wb_p) rg += lam_c6_adj * (vp - wb_p[p]);
                                rs[p] -= rg;
                                df[p] += lam0_c6_p + deg_adj * lam_c6_adj;
                            }
                            for (size_t c = c_beg; c < c_end; ++c) {
                                const size_t j = C_p + c;
                                const float vj = wb[j];
                                const float l0 = (hmap.canon_is_large[c] != 0u) ? lam0_c6_c : lam0_c6_s;
                                float rg = l0 * vj;
                                if (wb_m) rg += lam_c6_adj * (vj - wb_m[j]);
                                if (wb_p) rg += lam_c6_adj * (vj - wb_p[j]);
                                rs[j] -= rg;
                                df[j] += l0 + deg_adj * lam_c6_adj;
                            }
                        }
                        float* grs = r_vec.data() + static_cast<size_t>(glob_blk) * stride;
                        float* gdf = diag_full.data() + static_cast<size_t>(glob_blk) * stride;
                        const float* tgr0 = t_glob_buf1[0].data();
                        const float* tgd0 = t_glob_buf2[0].data();
                        for (size_t j = j0; j < j1; ++j) { grs[j] = tgr0[j]; gdf[j] = tgd0[j]; }
                        for (int t = 1; t < n_threads; ++t) {
                            const float* tgr = t_glob_buf1[static_cast<size_t>(t)].data();
                            const float* tgd = t_glob_buf2[static_cast<size_t>(t)].data();
                            for (size_t j = j0; j < j1; ++j) { grs[j] += tgr[j]; gdf[j] += tgd[j]; }
                        }
                        const float* wg = w_vec.data() + static_cast<size_t>(glob_blk) * stride;
                        for (size_t p = j0; p < p_end; ++p) {
                            grs[p] -= lam0_glob_p * wg[p];
                            gdf[p] += lam0_glob_p;
                        }
                        for (size_t c = c_beg; c < c_end; ++c) {
                            const size_t j = C_p + c;
                            const float l0 = (hmap.canon_is_large[c] != 0u) ? lam0_glob_c : lam0_glob_s;
                            grs[j] -= l0 * wg[j];
                            gdf[j] += l0;
                        }
                    });
                    for (int blk = n_stages; blk < total_blocks; ++blk) {
                        float* rs = r_vec.data() + static_cast<size_t>(blk) * stride;
                        float* df = diag_full.data() + static_cast<size_t>(blk) * stride;
                        std::fill(rs + active_len, rs + stride, 0.0f);
                        std::fill(df + active_len, df + stride, 0.0f);
                    }
                }

                // 2. Factorize SPD congruence preconditioner M^{-1} and initialize PCG
                precond.factorize(hmap, diag_full, diag_single_c,
                                  run_stage_parallel, run_parent_parallel, run_child_parallel, run_ms_elem_parallel);
                precond.apply(hmap, r_vec, z_vec,
                              run_stage_parallel, run_parent_parallel, run_child_parallel, run_ms_elem_parallel);

                std::vector<double> t_dot(static_cast<size_t>(n_threads), 0.0);
                run_block_parallel([&](int tid, int s0, int s1) {
                    double acc = 0.0;
                    const size_t off0 = static_cast<size_t>(s0) * stride;
                    const size_t off1 = static_cast<size_t>(s1) * stride;
                    for (size_t i = off0; i < off1; ++i) {
                        dw_vec[i] = 0.0f;
                        p_vec[i]  = z_vec[i];
                        acc += static_cast<double>(r_vec[i]) * static_cast<double>(z_vec[i]);
                    }
                    t_dot[static_cast<size_t>(tid)] = acc;
                });
                double rz = 0.0;
                for (double v : t_dot) rz += v;

                // 3. PCG inner iterations
                for (int it = 0; it < n_inner && rz > 1.0e-18; ++it) {
                    // Ap = (J^T (X^T H_single X + D_pr^T H_pr D_pr) J + L_reg) p
                    run_stage_parallel([&](int tid, int s0, int s1) {
                        double pAp_local = 0.0;
                        float* eff_p  = use_ms ? t_eff_buf[static_cast<size_t>(tid)].data() : nullptr;
                        float* tc6_a  = use_ms ? t_c6_buf1[static_cast<size_t>(tid)].data() : nullptr;
                        float* tglb_a = use_ms ? t_glob_buf1[static_cast<size_t>(tid)].data() : nullptr;
                        if (use_ms) {
                            const int c6_lo = t_c6_lo[static_cast<size_t>(tid)];
                            const int c6_hi = t_c6_hi[static_cast<size_t>(tid)];
                            if (c6_lo <= c6_hi) {
                                const size_t c6_beg = static_cast<size_t>(c6_lo) * active_len;
                                const size_t c6_end = static_cast<size_t>(c6_hi + 1) * active_len;
                                std::fill(tc6_a + c6_beg, tc6_a + c6_end, 0.0f);
                            }
                            std::fill(tglb_a, tglb_a + active_len, 0.0f);
                        }
                        uint32_t c_ids[kNumPatterns];
                        uint16_t p_ids[kNumPatterns];
                        uint32_t c_ids0[kNumPatterns], c_ids1[kNumPatterns];
                        uint16_t p_ids0[kNumPatterns], p_ids1[kNumPatterns];
                        const uint32_t* pco = hmap.pat_canon_off.data();
                        for (int st = s0; st < s1; ++st) {
                            const float* ps  = p_vec.data() + static_cast<size_t>(st) * stride;
                            const float* pes = build_eff_stage(p_vec, st, eff_p);
                            float*       aps = Ap_vec.data() + static_cast<size_t>(st) * stride;
                            std::fill(aps, aps + stride, 0.0f);

                            float* apsc = aps + C_p;
                            const float* pec = pes + C_p;
                            const size_t b0 = stage_off[static_cast<size_t>(st)];
                            const size_t b1 = stage_off[static_cast<size_t>(st + 1)];
                            for (size_t i = b0; i < b1; ++i) {
                                const auto& cs = samples[i];
                                float xp = pes[bias_off];
                                if constexpr (kHasSurplus) xp += pes[bias_off + 1u + cs.disc_p];
                                if constexpr (kHasGlobalFeats) {
                                    xp += pes[par_off + cs.parity_idx] + pes[pot_off + cs.potmob_idx] + pes[est_off + cs.estab_idx];
                                }
                                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                                float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
                                for (int p = 0; p < kNumPatterns; p += 8) {
                                    const uint32_t id0 = pco[p + 0] + cs.local_canon[p + 0];
                                    const uint32_t id1 = pco[p + 1] + cs.local_canon[p + 1];
                                    const uint32_t id2 = pco[p + 2] + cs.local_canon[p + 2];
                                    const uint32_t id3 = pco[p + 3] + cs.local_canon[p + 3];
                                    const uint32_t id4 = pco[p + 4] + cs.local_canon[p + 4];
                                    const uint32_t id5 = pco[p + 5] + cs.local_canon[p + 5];
                                    const uint32_t id6 = pco[p + 6] + cs.local_canon[p + 6];
                                    const uint32_t id7 = pco[p + 7] + cs.local_canon[p + 7];
                                    c_ids[p + 0] = id0; c_ids[p + 1] = id1; c_ids[p + 2] = id2; c_ids[p + 3] = id3;
                                    c_ids[p + 4] = id4; c_ids[p + 5] = id5; c_ids[p + 6] = id6; c_ids[p + 7] = id7;
                                    t0 += pec[id0]; t1 += pec[id1]; t2 += pec[id2]; t3 += pec[id3];
                                    t4 += pec[id4]; t5 += pec[id5]; t6 += pec[id6]; t7 += pec[id7];
                                }
                                xp += ((t0 + t1) + (t2 + t3)) + ((t4 + t5) + (t6 + t7));
                                if (use_hier) {
                                    for (size_t ap = 0u; ap < n_apats; ++ap) {
                                        const uint8_t sp = hmap.active_parent_pats[ap].src_pat_idx;
                                        const uint16_t pid = hmap.child_to_parent[c_ids[sp]];
                                        p_ids[ap] = pid;
                                        xp += pes[pid];
                                    }
                                }
                                const float hxp = h_arr[i] * xp;
                                for (int p = 0; p < kNumPatterns; ++p) {
                                    apsc[c_ids[p]] += hxp;
                                }
                                if (use_hier) {
                                    for (size_t ap = 0u; ap < n_apats; ++ap) {
                                        aps[p_ids[ap]] += hxp;
                                    }
                                }
                                aps[bias_off] += hxp;
                                if constexpr (kHasSurplus) aps[bias_off + 1u + cs.disc_p] += hxp;
                                if constexpr (kHasGlobalFeats) {
                                    aps[par_off + cs.parity_idx] += hxp;
                                    aps[pot_off + cs.potmob_idx] += hxp;
                                    aps[est_off + cs.estab_idx]  += hxp;
                                }
                            }

                            if (!l2_warmstart) {
                                const size_t pb0 = pair_stage_off[static_cast<size_t>(st)];
                                const size_t pb1 = pair_stage_off[static_cast<size_t>(st + 1)];
                                for (size_t k = pb0; k < pb1; ++k) {
                                    const auto& cp = pairs_pcg[k];
                                    float dp0 = pes[bias_off];
                                    float dp1 = pes[bias_off];
                                    if constexpr (kHasSurplus) {
                                        dp0 += pes[bias_off + 1u + cp.dp[0]];
                                        dp1 += pes[bias_off + 1u + cp.dp[1]];
                                    }
                                    if constexpr (kHasGlobalFeats) {
                                        dp0 += pes[par_off + cp.par[0]] + pes[pot_off + cp.pot[0]] + pes[est_off + cp.est[0]];
                                        dp1 += pes[par_off + cp.par[1]] + pes[pot_off + cp.pot[1]] + pes[est_off + cp.est[1]];
                                    }
                                    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
                                    float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;
                                    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
                                    float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;
                                    for (int p = 0; p < kNumPatterns; p += 8) {
                                        const uint32_t x0 = pco[p + 0] + cp.local_canon[0][p + 0];
                                        const uint32_t x1 = pco[p + 1] + cp.local_canon[0][p + 1];
                                        const uint32_t x2 = pco[p + 2] + cp.local_canon[0][p + 2];
                                        const uint32_t x3 = pco[p + 3] + cp.local_canon[0][p + 3];
                                        const uint32_t x4 = pco[p + 4] + cp.local_canon[0][p + 4];
                                        const uint32_t x5 = pco[p + 5] + cp.local_canon[0][p + 5];
                                        const uint32_t x6 = pco[p + 6] + cp.local_canon[0][p + 6];
                                        const uint32_t x7 = pco[p + 7] + cp.local_canon[0][p + 7];
                                        c_ids0[p + 0] = x0; c_ids0[p + 1] = x1; c_ids0[p + 2] = x2; c_ids0[p + 3] = x3;
                                        c_ids0[p + 4] = x4; c_ids0[p + 5] = x5; c_ids0[p + 6] = x6; c_ids0[p + 7] = x7;
                                        a0_0 += pec[x0]; a0_1 += pec[x1]; a0_2 += pec[x2]; a0_3 += pec[x3];
                                        a0_4 += pec[x4]; a0_5 += pec[x5]; a0_6 += pec[x6]; a0_7 += pec[x7];

                                        const uint32_t y0 = pco[p + 0] + cp.local_canon[1][p + 0];
                                        const uint32_t y1 = pco[p + 1] + cp.local_canon[1][p + 1];
                                        const uint32_t y2 = pco[p + 2] + cp.local_canon[1][p + 2];
                                        const uint32_t y3 = pco[p + 3] + cp.local_canon[1][p + 3];
                                        const uint32_t y4 = pco[p + 4] + cp.local_canon[1][p + 4];
                                        const uint32_t y5 = pco[p + 5] + cp.local_canon[1][p + 5];
                                        const uint32_t y6 = pco[p + 6] + cp.local_canon[1][p + 6];
                                        const uint32_t y7 = pco[p + 7] + cp.local_canon[1][p + 7];
                                        c_ids1[p + 0] = y0; c_ids1[p + 1] = y1; c_ids1[p + 2] = y2; c_ids1[p + 3] = y3;
                                        c_ids1[p + 4] = y4; c_ids1[p + 5] = y5; c_ids1[p + 6] = y6; c_ids1[p + 7] = y7;
                                        a1_0 += pec[y0]; a1_1 += pec[y1]; a1_2 += pec[y2]; a1_3 += pec[y3];
                                        a1_4 += pec[y4]; a1_5 += pec[y5]; a1_6 += pec[y6]; a1_7 += pec[y7];
                                    }
                                    dp0 += ((a0_0 + a0_1) + (a0_2 + a0_3)) + ((a0_4 + a0_5) + (a0_6 + a0_7));
                                    dp1 += ((a1_0 + a1_1) + (a1_2 + a1_3)) + ((a1_4 + a1_5) + (a1_6 + a1_7));
                                    if (use_hier) {
                                        for (size_t ap = 0u; ap < n_apats; ++ap) {
                                            const uint8_t sp = hmap.active_parent_pats[ap].src_pat_idx;
                                            const uint16_t q0 = hmap.child_to_parent[c_ids0[sp]];
                                            const uint16_t q1 = hmap.child_to_parent[c_ids1[sp]];
                                            p_ids0[ap] = q0;
                                            p_ids1[ap] = q1;
                                            dp0 += pes[q0];
                                            dp1 += pes[q1];
                                        }
                                    }
                                    const float dm  = static_cast<float>(cp.sgn[0]) * dp0 - static_cast<float>(cp.sgn[1]) * dp1;
                                    const float hdm = h_pair_arr[k] * dm;
                                    const float a0  = hdm * static_cast<float>(cp.sgn[0]);
                                    const float a1  = -hdm * static_cast<float>(cp.sgn[1]);
                                    for (int p = 0; p < kNumPatterns; ++p) {
                                        apsc[c_ids0[p]] += a0;
                                        apsc[c_ids1[p]] += a1;
                                    }
                                    if (use_hier) {
                                        for (size_t ap = 0u; ap < n_apats; ++ap) {
                                            aps[p_ids0[ap]] += a0;
                                            aps[p_ids1[ap]] += a1;
                                        }
                                    }
                                    if (cp.sgn[0] != cp.sgn[1]) aps[bias_off] += (a0 + a1);
                                    if constexpr (kHasSurplus) {
                                        aps[bias_off + 1u + cp.dp[0]] += a0;
                                        aps[bias_off + 1u + cp.dp[1]] += a1;
                                    }
                                    if constexpr (kHasGlobalFeats) {
                                        aps[par_off + cp.par[0]] += a0; aps[par_off + cp.par[1]] += a1;
                                        aps[pot_off + cp.pot[0]] += a0; aps[pot_off + cp.pot[1]] += a1;
                                        aps[est_off + cp.est[0]] += a0; aps[est_off + cp.est[1]] += a1;
                                    }
                                }
                            }

                            if (use_ms) {
                                float* c6a = tc6_a + static_cast<size_t>(st / 10) * active_len;
                                for (size_t j = 0u; j < active_len; ++j) {
                                    c6a[j]    += aps[j];
                                    tglb_a[j] += aps[j];
                                }
                            }

                            const float* p_m2 = (st >= 2) ? (p_vec.data() + static_cast<size_t>(st - 2) * stride) : nullptr;
                            const float* p_p2 = (st + 2 < n_stages) ? (p_vec.data() + static_cast<size_t>(st + 2) * stride) : nullptr;
                            const float* p_m1 = (st >= 1) ? (p_vec.data() + static_cast<size_t>(st - 1) * stride) : nullptr;
                            const float* p_p1 = (st + 1 < n_stages) ? (p_vec.data() + static_cast<size_t>(st + 1) * stride) : nullptr;
                            const float l_m1  = p_m1 ? lamodd_edge[static_cast<size_t>(st - 1)] : 0.0f;
                            const float l_p1  = p_p1 ? lamodd_edge[static_cast<size_t>(st)] : 0.0f;

                            for (size_t p = 0u; p < C_p; ++p) {
                                const float vp = ps[p];
                                float reg_p = lam0_p * vp;
                                if (p_m2) reg_p += lameven_p * (vp - p_m2[p]);
                                if (p_p2) reg_p += lameven_p * (vp - p_p2[p]);
                                if (p_m1) reg_p += l_m1 * (vp - p_m1[p]);
                                if (p_p1) reg_p += l_p1 * (vp - p_p1[p]);
                                aps[p] += reg_p;
                                pAp_local += static_cast<double>(vp) * static_cast<double>(aps[p]);
                            }
                            for (size_t c = 0u; c < C_c; ++c) {
                                const size_t j = C_p + c;
                                const float vj = ps[j];
                                float reg_p = lam0_c[c] * vj;
                                const float le = lameven_c[c];
                                if (p_m2) reg_p += le * (vj - p_m2[j]);
                                if (p_p2) reg_p += le * (vj - p_p2[j]);
                                if (p_m1) reg_p += l_m1 * (vj - p_m1[j]);
                                if (p_p1) reg_p += l_p1 * (vj - p_p1[j]);
                                aps[j] += reg_p;
                                pAp_local += static_cast<double>(vj) * static_cast<double>(aps[j]);
                            }
                            aps[bias_off] += kBiasL2 * ps[bias_off];
                            pAp_local += static_cast<double>(ps[bias_off]) * static_cast<double>(aps[bias_off]);
                            if constexpr (kHasSurplus) {
                                for (size_t k = 0u; k < S_tail; ++k) {
                                    const size_t j = bias_off + 1u + k;
                                    const float vj = ps[j];
                                    float reg_p = s_l2 * vj;
                                    if (p_m2) reg_p += s_le * (vj - p_m2[j]);
                                    if (p_p2) reg_p += s_le * (vj - p_p2[j]);
                                    if (p_m1) reg_p += l_m1 * (vj - p_m1[j]);
                                    if (p_p1) reg_p += l_p1 * (vj - p_p1[j]);
                                    aps[j] += reg_p;
                                    pAp_local += static_cast<double>(vj) * static_cast<double>(aps[j]);
                                }
                            }
                        }
                        t_dot[static_cast<size_t>(tid)] = pAp_local;
                    });
                    double pAp = 0.0;
                    for (double v : t_dot) pAp += v;
                    if (use_ms) {
                        run_ms_elem_parallel([&](int tid, size_t j0, size_t j1) {
                            double local_pAp = 0.0;
                            const size_t p_end = std::min(j1, C_p);
                            const size_t c_beg = (j0 > C_p) ? (j0 - C_p) : 0u;
                            const size_t c_end = (j1 > C_p) ? (j1 - C_p) : 0u;
                            for (int b = 0; b < kNumCoarse; ++b) {
                                float* aps = Ap_vec.data() + static_cast<size_t>(n_stages + b) * stride;
                                const auto& owners = c6_owners[static_cast<size_t>(b)];
                                if (owners.empty()) {
                                    for (size_t j = j0; j < j1; ++j) aps[j] = 0.0f;
                                } else {
                                    const int t0 = owners[0];
                                    const float* sa0 = t_c6_buf1[static_cast<size_t>(t0)].data() + static_cast<size_t>(b) * active_len;
                                    for (size_t j = j0; j < j1; ++j) aps[j] = sa0[j];
                                    for (size_t oi = 1u; oi < owners.size(); ++oi) {
                                        const int t = owners[oi];
                                        const float* sa = t_c6_buf1[static_cast<size_t>(t)].data() + static_cast<size_t>(b) * active_len;
                                        for (size_t j = j0; j < j1; ++j) aps[j] += sa[j];
                                    }
                                }
                                const float* pb   = p_vec.data() + static_cast<size_t>(n_stages + b) * stride;
                                const float* pb_m = (b > 0) ? (p_vec.data() + static_cast<size_t>(n_stages + b - 1) * stride) : nullptr;
                                const float* pb_p = (b + 1 < kNumCoarse) ? (p_vec.data() + static_cast<size_t>(n_stages + b + 1) * stride) : nullptr;
                                for (size_t p = j0; p < p_end; ++p) {
                                    const float vp = pb[p];
                                    float rp = lam0_c6_p * vp;
                                    if (pb_m) rp += lam_c6_adj * (vp - pb_m[p]);
                                    if (pb_p) rp += lam_c6_adj * (vp - pb_p[p]);
                                    aps[p] += rp;
                                    local_pAp += static_cast<double>(vp) * static_cast<double>(aps[p]);
                                }
                                for (size_t c = c_beg; c < c_end; ++c) {
                                    const size_t j = C_p + c;
                                    const float vj = pb[j];
                                    const float l0 = (hmap.canon_is_large[c] != 0u) ? lam0_c6_c : lam0_c6_s;
                                    float rp = l0 * vj;
                                    if (pb_m) rp += lam_c6_adj * (vj - pb_m[j]);
                                    if (pb_p) rp += lam_c6_adj * (vj - pb_p[j]);
                                    aps[j] += rp;
                                    local_pAp += static_cast<double>(vj) * static_cast<double>(aps[j]);
                                }
                            }
                            float* gaps = Ap_vec.data() + static_cast<size_t>(glob_blk) * stride;
                            const float* tga0 = t_glob_buf1[0].data();
                            for (size_t j = j0; j < j1; ++j) gaps[j] = tga0[j];
                            for (int t = 1; t < n_threads; ++t) {
                                const float* tga = t_glob_buf1[static_cast<size_t>(t)].data();
                                for (size_t j = j0; j < j1; ++j) gaps[j] += tga[j];
                            }
                            const float* pg = p_vec.data() + static_cast<size_t>(glob_blk) * stride;
                            for (size_t p = j0; p < p_end; ++p) {
                                const float vp = pg[p];
                                gaps[p] += lam0_glob_p * vp;
                                local_pAp += static_cast<double>(vp) * static_cast<double>(gaps[p]);
                            }
                            for (size_t c = c_beg; c < c_end; ++c) {
                                const size_t j = C_p + c;
                                const float vj = pg[j];
                                const float l0 = (hmap.canon_is_large[c] != 0u) ? lam0_glob_c : lam0_glob_s;
                                gaps[j] += l0 * vj;
                                local_pAp += static_cast<double>(vj) * static_cast<double>(gaps[j]);
                            }
                            t_dot[static_cast<size_t>(tid)] = local_pAp;
                        });
                        for (double v : t_dot) pAp += v;
                        for (int blk = n_stages; blk < total_blocks; ++blk) {
                            float* aps = Ap_vec.data() + static_cast<size_t>(blk) * stride;
                            std::fill(aps + active_len, aps + stride, 0.0f);
                        }
                    }
                    if (pAp <= 1.0e-18 || !std::isfinite(pAp)) break;

                    const float alpha = static_cast<float>(rz / pAp);
                    run_block_parallel([&](int /*tid*/, int s0, int s1) {
                        const size_t off0 = static_cast<size_t>(s0) * stride;
                        const size_t off1 = static_cast<size_t>(s1) * stride;
                        for (size_t i = off0; i < off1; ++i) {
                            dw_vec[i] += alpha * p_vec[i];
                            r_vec[i]  -= alpha * Ap_vec[i];
                        }
                    });

                    precond.apply(hmap, r_vec, z_vec,
                                  run_stage_parallel, run_parent_parallel, run_child_parallel, run_ms_elem_parallel);
                    run_block_parallel([&](int tid, int s0, int s1) {
                        double rz_local = 0.0;
                        const size_t off0 = static_cast<size_t>(s0) * stride;
                        const size_t off1 = static_cast<size_t>(s1) * stride;
                        for (size_t i = off0; i < off1; ++i) {
                            rz_local += static_cast<double>(r_vec[i]) * static_cast<double>(z_vec[i]);
                        }
                        t_dot[static_cast<size_t>(tid)] = rz_local;
                    });
                    double rz_new = 0.0;
                    for (double v : t_dot) rz_new += v;
                    if (rz_new <= 1.0e-18 || !std::isfinite(rz_new)) break;

                    const float beta = static_cast<float>(rz_new / rz);
                    rz = rz_new;
                    run_block_parallel([&](int /*tid*/, int s0, int s1) {
                        const size_t off0 = static_cast<size_t>(s0) * stride;
                        const size_t off1 = static_cast<size_t>(s1) * stride;
                        for (size_t i = off0; i < off1; ++i) {
                            p_vec[i] = z_vec[i] + beta * p_vec[i];
                        }
                    });
                }

                // 4. Update weights: Outer 1 uses pure-L2 warm-start full step; Outer >= 2 uses strict backtracking
                if (l2_warmstart) {
                    run_block_parallel([&](int /*tid*/, int s0, int s1) {
                        const size_t off0 = static_cast<size_t>(s0) * stride;
                        const size_t off1 = static_cast<size_t>(s1) * stride;
                        for (size_t i = off0; i < off1; ++i) {
                            w_vec[i] += dw_vec[i];
                        }
                    });
                    cur_obj = eval_objective(w_vec);
                } else {
                    float applied_step = 0.0f;
                    bool accepted = false;
                    for (float step : {1.0f, 0.5f, 0.25f, 0.125f, 0.0625f, 0.03125f}) {
                        const float delta_step = step - applied_step;
                        run_block_parallel([&](int /*tid*/, int s0, int s1) {
                            const size_t off0 = static_cast<size_t>(s0) * stride;
                            const size_t off1 = static_cast<size_t>(s1) * stride;
                            for (size_t i = off0; i < off1; ++i) {
                                w_vec[i] += delta_step * dw_vec[i];
                            }
                        });
                        applied_step = step;
                        const double trial_obj = eval_objective(w_vec);
                        if (std::isfinite(trial_obj) && trial_obj <= cur_obj + 1.0e-9 * std::abs(cur_obj)) {
                            cur_obj = trial_obj;
                            accepted = true;
                            break;
                        }
                    }
                    if (!accepted && applied_step != 0.0f) {
                        const float revert_step = -applied_step;
                        run_block_parallel([&](int /*tid*/, int s0, int s1) {
                            const size_t off0 = static_cast<size_t>(s0) * stride;
                            const size_t off1 = static_cast<size_t>(s1) * stride;
                            for (size_t i = off0; i < off1; ++i) {
                                w_vec[i] += revert_step * dw_vec[i];
                            }
                        });
                    }
                }

                double v_mae = 0.0, v_close = 0.0, v_mid = 0.0, v_slope = 0.0, v_pair = 0.0;
                eval_val_pcg(w_vec, v_mae, v_close, v_mid, v_slope, v_pair);
                rep.phase1_close_mae = v_close;
                const double o_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ot0).count();
                std::printf("[PCG Outer %d/%d] Loss=%.4f ValMAE=%.4f CloseValMAE=%.4f mid20_30=%.4f ValSlope=%.3f PairAcc=%.4f (%.2fs)\n",
                            outer + 1, n_outer, cur_obj, v_mae, v_close, v_mid, v_slope, v_pair, o_sec);
            }
            rep.pcg_loss_final = cur_obj;

            // E19-A: Losslessly fold Global-1 + Coarse-6 into Fine-60 (0 inference cycles)
            if (use_ms) {
                run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                    for (int st = s0; st < s1; ++st) {
                        float* ws         = w_vec.data() + static_cast<size_t>(st) * stride;
                        const float* wc6  = w_vec.data() + static_cast<size_t>(n_stages + (st / 10)) * stride;
                        const float* wglb = w_vec.data() + static_cast<size_t>(glob_blk) * stride;
                        for (size_t j = 0u; j < active_len; ++j) {
                            ws[j] += wc6[j] + wglb[j];
                        }
                    }
                });
            }

            // Log child observation rarity stats (E15-B hook)
            {
                size_t rare_cnt = 0u, unseen_cnt = 0u;
                const size_t tot_cc = child_obs_cnt.size();
                for (uint32_t c : child_obs_cnt) {
                    if (c == 0u) ++unseen_cnt;
                    if (c <= 5u) ++rare_cnt;
                }
                const double denom = static_cast<double>(std::max<size_t>(1u, tot_cc));
                std::printf("HierPCG Stats: C_p=%zu C_c=%zu pairs=%zu | rare(n<=5)=%.1f%% unseen(n==0)=%.1f%%\n",
                            C_p, C_c, N_pairs,
                            100.0 * static_cast<double>(rare_cnt) / denom,
                            100.0 * static_cast<double>(unseen_cnt) / denom);
            }

            if (cfg.mlp_complete && kHasGlobalFeats) {
                std::printf("HierPCG: --mlp-complete is not supported for P2CoreV3 (global LUTs); falling back to standard lossless unfold.\n");
            }
            if (cfg.mlp_complete && !kHasGlobalFeats) {
                // =============================================================
                // Phase E15-B: Table-domain small MLP rare-state completion
                //   1) Fold shared 8c parent -> w_folded & p_prior
                //   2) Per-type small MLP training & D4-symmetric baking
                //   3) Tapered De-Shrunk EB fusion + RareVal auto kappa search
                //   4) Optional 1-pass MAP prior-centered PCG refit (with guard)
                // =============================================================
                const auto mlp_t0 = std::chrono::steady_clock::now();
                const size_t n_sc = static_cast<size_t>(n_stages) * C_c;
                std::vector<float> w_folded(n_sc, 0.0f);
                std::vector<float> p_prior(n_sc, 0.0f);
                run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                    for (int st = s0; st < s1; ++st) {
                        const float* ws = w_vec.data() + static_cast<size_t>(st) * stride;
                        const float* wc = ws + C_p;
                        float* wf       = w_folded.data() + static_cast<size_t>(st) * C_c;
                        float* pp       = p_prior.data() + static_cast<size_t>(st) * C_c;
                        for (size_t c = 0u; c < C_c; ++c) {
                            float pr = 0.0f;
                            if (use_hier) {
                                const uint16_t pid = hmap.child_to_parent[c];
                                if (pid != HierParentMap::kNoParent) {
                                    pr = ws[pid] * hmap.parent_inv_share[pid];
                                }
                            }
                            pp[c] = pr;
                            wf[c] = wc[c] + pr;
                        }
                    }
                });

                const MlpCompleteResult mlp_res = train_and_bake_table_mlps<EvalT>(
                    hmap, w_folded, child_obs_cnt, n_stages,
                    cfg.mlp_hidden, cfg.mlp_epochs, cfg.mlp_min_obs,
                    32u, n_threads, cfg.seed ^ 0xE15B0001ULL);
                const double mlp_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - mlp_t0).count();

                // 2-group classification: cliff (tid 0..3) vs smooth (tid 4,5,6,15)
                std::vector<uint8_t> canon_is_cliff(C_c, 0u);
                for (int tid = 0; tid < kNumTypes; ++tid) {
                    if (tid > 3) continue;
                    const uint32_t off0 = hmap.type_canon_off[static_cast<size_t>(tid)];
                    const uint32_t off1 = (tid + 1 < kNumTypes) ? hmap.type_canon_off[static_cast<size_t>(tid + 1)] : hmap.C_c;
                    for (uint32_t c = off0; c < off1; ++c) canon_is_cliff[c] = 1u;
                }

                // Compact validation set for fast RareVal / AllVal evaluation
                struct ValCompact {
                    uint32_t cids[kNumPatterns];
                    float    target;
                    uint8_t  stage;
                    uint8_t  disc_p;
                    uint8_t  is_rare;
                    uint8_t  is_close;
                };
                std::vector<ValCompact> val_comp;
                val_comp.reserve(val_idx.size());
                size_t rare_cnt_v = 0u;
                {
                    uint16_t eff[kNumPatterns];
                    for (uint64_t idx : val_idx) {
                        const Sample32& s = at_merged(idx);
                        double target = 0.0;
                        (void)compute_p2core_sample_weight_and_target(s, target, cfg.continuous_w_fin);
                        const int ply   = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                        const int st_id = stage_of(ply);
                        EvalT::extract_indices(s.P, s.O, eff);
                        ValCompact vc{};
                        bool has_rare = false;
                        const size_t obs_base = static_cast<size_t>(st_id) * C_c;
                        for (int p = 0; p < kNumPatterns; ++p) {
                            const uint32_t cid = hmap.raw_to_canon[tbl.w_off[static_cast<size_t>(p)] + eff[p]];
                            vc.cids[p] = cid;
                            if (hmap.canon_is_large[cid] != 0u && child_obs_cnt[obs_base + cid] <= 10u) {
                                has_rare = true;
                            }
                        }
                        vc.target   = static_cast<float>(target);
                        vc.stage    = static_cast<uint8_t>(st_id);
                        vc.disc_p   = static_cast<uint8_t>(bb::popcount(s.P));
                        vc.is_rare  = has_rare ? 1u : 0u;
                        vc.is_close = (std::abs(target) <= 12.0) ? 1u : 0u;
                        if (has_rare) ++rare_cnt_v;
                        val_comp.push_back(vc);
                    }
                }
                const bool use_rare_subset = (rare_cnt_v >= 64u);

                // Evaluate (AllVal MAE, CloseVal MAE, RareVal CloseMAE) on a flat canonical table [n_stages * flat_stride]
                const size_t flat_stride = C_c + 1u + S_surp;
                const size_t flat_bias   = C_c;
                auto eval_flat_val = [&](const std::vector<float>& flat_w,
                                         double& out_all_mae, double& out_close_mae,
                                         double& out_rare_close_mae) {
                    double all_abs = 0.0, close_abs = 0.0, rare_c_abs = 0.0, rare_a_abs = 0.0;
                    uint64_t n_all = 0u, n_close = 0u, n_rare_c = 0u, n_rare_a = 0u;
                    for (const auto& vc : val_comp) {
                        const float* ws = flat_w.data() + static_cast<size_t>(vc.stage) * flat_stride;
                        float pred = ws[flat_bias];
                        if constexpr (kHasSurplus) pred += ws[flat_bias + 1u + vc.disc_p];
                        for (int p = 0; p < kNumPatterns; ++p) pred += ws[vc.cids[p]];
                        const double err = std::abs(static_cast<double>(pred) - static_cast<double>(vc.target));
                        all_abs += err; ++n_all;
                        if (vc.is_close) { close_abs += err; ++n_close; }
                        if (!use_rare_subset || vc.is_rare) {
                            rare_a_abs += err; ++n_rare_a;
                            if (vc.is_close) { rare_c_abs += err; ++n_rare_c; }
                        }
                    }
                    out_all_mae   = n_all   ? (all_abs / static_cast<double>(n_all))     : 0.0;
                    out_close_mae = n_close ? (close_abs / static_cast<double>(n_close)) : out_all_mae;
                    out_rare_close_mae = n_rare_c
                        ? (rare_c_abs / static_cast<double>(n_rare_c))
                        : (n_rare_a ? (rare_a_abs / static_cast<double>(n_rare_a)) : out_all_mae);
                };

                auto build_fused_flat = [&](float k_cliff, float k_smooth, std::vector<float>& out_flat) {
                    out_flat.resize(static_cast<size_t>(n_stages) * flat_stride);
                    run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                        for (int st = s0; st < s1; ++st) {
                            const float* ws = w_vec.data() + static_cast<size_t>(st) * stride;
                            const size_t sc_off = static_cast<size_t>(st) * C_c;
                            float* dst_f = out_flat.data() + static_cast<size_t>(st) * flat_stride;
                            for (size_t c = 0u; c < C_c; ++c) {
                                const bool is_lg = (hmap.canon_is_large[c] != 0u);
                                const float kv   = canon_is_cliff[c] ? k_cliff : k_smooth;
                                dst_f[c] = tapered_deshrunk_eb(
                                    w_folded[sc_off + c], p_prior[sc_off + c], mlp_res.w_mlp[sc_off + c],
                                    child_obs_cnt[sc_off + c], lam0_c[c], is_lg, kv);
                            }
                            dst_f[flat_bias] = ws[bias_off];
                            if constexpr (kHasSurplus) {
                                for (size_t k = 0u; k < S_surp; ++k) {
                                    dst_f[flat_bias + 1u + k] = ws[bias_off + 1u + k];
                                }
                            }
                        }
                    });
                };

                // Baseline (kappa = 0) metrics
                std::vector<float> flat_baked;
                build_fused_flat(0.0f, 0.0f, flat_baked);
                double base_all_mae = 0.0, base_close_mae = 0.0, base_rare_close = 0.0;
                eval_flat_val(flat_baked, base_all_mae, base_close_mae, base_rare_close);

                float kappa_cliff  = cfg.mlp_kappa;
                float kappa_smooth = cfg.mlp_kappa;
                if (cfg.mlp_kappa < 0.0f) {
                    constexpr std::array<float, 7> kGrid = {0.0f, 4.0f, 8.0f, 12.0f, 16.0f, 24.0f, 32.0f};
                    double best_rc = base_rare_close;
                    float best_common = 0.0f;
                    std::vector<float> trial_flat;
                    for (float kv : kGrid) {
                        if (kv == 0.0f) continue;
                        build_fused_flat(kv, kv, trial_flat);
                        double a_m = 0.0, c_m = 0.0, r_m = 0.0;
                        eval_flat_val(trial_flat, a_m, c_m, r_m);
                        if (r_m < best_rc) { best_rc = r_m; best_common = kv; }
                    }
                    kappa_cliff  = best_common;
                    kappa_smooth = best_common;
                    // 1D coordinate search for cliff group
                    for (float kv : kGrid) {
                        if (kv == kappa_cliff) continue;
                        build_fused_flat(kv, kappa_smooth, trial_flat);
                        double a_m = 0.0, c_m = 0.0, r_m = 0.0;
                        eval_flat_val(trial_flat, a_m, c_m, r_m);
                        if (r_m < best_rc) { best_rc = r_m; kappa_cliff = kv; }
                    }
                    // 1D coordinate search for smooth group
                    for (float kv : kGrid) {
                        if (kv == kappa_smooth) continue;
                        build_fused_flat(kappa_cliff, kv, trial_flat);
                        double a_m = 0.0, c_m = 0.0, r_m = 0.0;
                        eval_flat_val(trial_flat, a_m, c_m, r_m);
                        if (r_m < best_rc) { best_rc = r_m; kappa_smooth = kv; }
                    }
                }

                build_fused_flat(kappa_cliff, kappa_smooth, flat_baked);
                double baked_all_mae = 0.0, baked_close_mae = 0.0, baked_rare_close = 0.0;
                eval_flat_val(flat_baked, baked_all_mae, baked_close_mae, baked_rare_close);
                rep.phase1_close_mae = baked_close_mae;
                std::printf("MLPComplete: train_rows=%zu epochs=%d (%.1fs) | kappa_cliff=%.1f kappa_smooth=%.1f | RareVal CloseMAE: %.4f -> %.4f (AllVal MAE: %.4f -> %.4f)\n",
                            mlp_res.train_rows, cfg.mlp_epochs, mlp_sec,
                            static_cast<double>(kappa_cliff), static_cast<double>(kappa_smooth),
                            base_rare_close, baked_rare_close, base_all_mae, baked_all_mae);

                // Optional 1-pass MAP prior-centered PCG refit in flat canonical space
                if (cfg.mlp_map_pcg && cfg.mlp_map_inner > 0 && (kappa_cliff > 0.0f || kappa_smooth > 0.0f)) {
                    const auto map_t0 = std::chrono::steady_clock::now();
                    const size_t F_tot = static_cast<size_t>(n_stages) * flat_stride;
                    const std::vector<float>& w_prior = flat_baked;
                    std::vector<float> w_map = w_prior;
                    std::vector<float> lam_eb(n_sc, cfg.pcg_lam0_small);
                    run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                        for (int st = s0; st < s1; ++st) {
                            const size_t off = static_cast<size_t>(st) * C_c;
                            for (size_t c = 0u; c < C_c; ++c) {
                                float le = lam0_c[c];
                                if (hmap.canon_is_large[c] != 0u) {
                                    const uint32_t n = child_obs_cnt[off + c];
                                    const float kc   = canon_is_cliff[c] ? kappa_cliff : kappa_smooth;
                                    if (kc <= 0.0f) {
                                        le = lam0_c[c];
                                    } else if (n <= 10u) {
                                        le = kc;
                                    } else if (n <= 32u) {
                                        const float taper = std::clamp(1.0f - static_cast<float>(n - 10u) / 22.0f, 0.0f, 1.0f);
                                        le = kc * taper + cfg.pcg_lam0_small * (1.0f - taper);
                                    } else {
                                        le = cfg.pcg_lam0_small;
                                    }
                                }
                                lam_eb[off + c] = std::max(1.0e-3f, le);
                            }
                        }
                    });

                    auto predict_flat_local = [&](const float* ws, const uint16_t local_c[kNumPatterns], uint8_t dp) noexcept -> float {
                        float pred = ws[flat_bias];
                        if constexpr (kHasSurplus) pred += ws[flat_bias + 1u + dp];
                        for (int p = 0; p < kNumPatterns; ++p) {
                            pred += ws[hmap.pat_canon_off[static_cast<size_t>(p)] + local_c[p]];
                        }
                        return pred;
                    };

                    auto eval_map_objective = [&](const std::vector<float>& wv) -> double {
                        std::vector<double> t_obj(static_cast<size_t>(n_threads), 0.0);
                        run_stage_parallel([&](int tid, int s0, int s1) {
                            double acc = 0.0;
                            for (int st = s0; st < s1; ++st) {
                                const float* ws = wv.data() + static_cast<size_t>(st) * flat_stride;
                                const float* wp = w_prior.data() + static_cast<size_t>(st) * flat_stride;
                                const float* le = lam_eb.data() + static_cast<size_t>(st) * C_c;
                                const size_t b0 = stage_off[static_cast<size_t>(st)];
                                const size_t b1 = stage_off[static_cast<size_t>(st + 1)];
                                for (size_t i = b0; i < b1; ++i) {
                                    const auto& cs = samples[i];
                                    const float pred = predict_flat_local(ws, cs.local_canon, cs.disc_p);
                                    float li = 0.0f, gi = 0.0f, hi = 0.0f;
                                    pcg_sample_eval(pred, cs.target, cs.base_weight, (cs.is_endgame & 1u) != 0u, li, gi, hi);
                                    acc += static_cast<double>(li);
                                }
                                const size_t pb0 = pair_stage_off[static_cast<size_t>(st)];
                                const size_t pb1 = pair_stage_off[static_cast<size_t>(st + 1)];
                                for (size_t k = pb0; k < pb1; ++k) {
                                    const auto& cp = pairs_pcg[k];
                                    const float p0 = predict_flat_local(ws, cp.local_canon[0], cp.dp[0]);
                                    const float p1 = predict_flat_local(ws, cp.local_canon[1], cp.dp[1]);
                                    const float margin = static_cast<float>(cp.sgn[0]) * p0 - static_cast<float>(cp.sgn[1]) * p1;
                                    float lp = 0.0f, gp = 0.0f, hp = 0.0f;
                                    pcg_pair_eval(margin, cp.dy_target, cp.weight, lp, gp, hp);
                                    acc += static_cast<double>(lp);
                                }
                                double reg = 0.0;
                                const float db = ws[flat_bias] - wp[flat_bias];
                                reg += 0.5 * static_cast<double>(kBiasL2) * static_cast<double>(db) * static_cast<double>(db);
                                const float* ws_p2 = (st + 2 < n_stages) ? (wv.data() + static_cast<size_t>(st + 2) * flat_stride) : nullptr;
                                const float* ws_p1 = (st + 1 < n_stages) ? (wv.data() + static_cast<size_t>(st + 1) * flat_stride) : nullptr;
                                const float l_odd  = (st + 1 < n_stages) ? lamodd_edge[static_cast<size_t>(st)] : 0.0f;
                                for (size_t c = 0u; c < C_c; ++c) {
                                    const float dc = ws[c] - wp[c];
                                    reg += 0.5 * static_cast<double>(le[c]) * static_cast<double>(dc) * static_cast<double>(dc);
                                    if (ws_p2) {
                                        const float d2 = ws_p2[c] - ws[c];
                                        reg += 0.5 * static_cast<double>(lameven_c[c]) * static_cast<double>(d2) * static_cast<double>(d2);
                                    }
                                    if (ws_p1) {
                                        const float d1 = ws_p1[c] - ws[c];
                                        reg += 0.5 * static_cast<double>(l_odd) * static_cast<double>(d1) * static_cast<double>(d1);
                                    }
                                }
                                if constexpr (kHasSurplus) {
                                    for (size_t k = 0u; k < S_surp; ++k) {
                                        const size_t j = flat_bias + 1u + k;
                                        const float ds = ws[j] - wp[j];
                                        reg += 0.5 * static_cast<double>(s_l2) * static_cast<double>(ds) * static_cast<double>(ds);
                                        if (ws_p2) {
                                            const float d2 = ws_p2[j] - ws[j];
                                            reg += 0.5 * static_cast<double>(s_le) * static_cast<double>(d2) * static_cast<double>(d2);
                                        }
                                        if (ws_p1) {
                                            const float d1 = ws_p1[j] - ws[j];
                                            reg += 0.5 * static_cast<double>(l_odd) * static_cast<double>(d1) * static_cast<double>(d1);
                                        }
                                    }
                                }
                                acc += reg;
                            }
                            t_obj[static_cast<size_t>(tid)] = acc;
                        });
                        double tot = 0.0;
                        for (double v : t_obj) tot += v;
                        return tot;
                    };

                    const double map_obj_init = eval_map_objective(w_map);
                    std::vector<float> mr_vec(F_tot, 0.0f), mz_vec(F_tot, 0.0f), mp_vec(F_tot, 0.0f);
                    std::vector<float> mAp_vec(F_tot, 0.0f), mdw_vec(F_tot, 0.0f), mdiag(F_tot, 0.0f);

                    // Assemble RHS = -(grad_data + grad_pair + L_stage * w_prior) and diagonal at w_map = w_prior
                    run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                        uint32_t c_ids[kNumPatterns];
                        std::pair<uint32_t, int8_t> pr_c[2 * kNumPatterns];
                        for (int st = s0; st < s1; ++st) {
                            const float* ws = w_map.data() + static_cast<size_t>(st) * flat_stride;
                            const float* le = lam_eb.data() + static_cast<size_t>(st) * C_c;
                            float* rs       = mr_vec.data() + static_cast<size_t>(st) * flat_stride;
                            float* df       = mdiag.data() + static_cast<size_t>(st) * flat_stride;
                            std::fill(rs, rs + flat_stride, 0.0f);
                            std::fill(df, df + flat_stride, 0.0f);

                            const size_t b0 = stage_off[static_cast<size_t>(st)];
                            const size_t b1 = stage_off[static_cast<size_t>(st + 1)];
                            for (size_t i = b0; i < b1; ++i) {
                                const auto& cs = samples[i];
                                float pred = ws[flat_bias];
                                if constexpr (kHasSurplus) pred += ws[flat_bias + 1u + cs.disc_p];
                                for (int p = 0; p < kNumPatterns; ++p) {
                                    const uint32_t cid = hmap.pat_canon_off[static_cast<size_t>(p)] + cs.local_canon[p];
                                    c_ids[p] = cid;
                                    pred += ws[cid];
                                }
                                float li = 0.0f, gi = 0.0f, hi = 0.0f;
                                pcg_sample_eval(pred, cs.target, cs.base_weight, (cs.is_endgame & 1u) != 0u, li, gi, hi);
                                h_arr[i] = hi;
                                for (int p = 0; p < kNumPatterns; ++p) rs[c_ids[p]] -= gi;
                                rs[flat_bias] -= gi;
                                if constexpr (kHasSurplus) rs[flat_bias + 1u + cs.disc_p] -= gi;

                                for (int tid_t = 0; tid_t < kNumTypes; ++tid_t) {
                                    const int p0 = type_pat_off[static_cast<size_t>(tid_t)];
                                    const int p1 = type_pat_off[static_cast<size_t>(tid_t + 1)];
                                    const int len = p1 - p0;
                                    if (len == 2) {
                                        const uint32_t a = c_ids[p0], b = c_ids[p0 + 1];
                                        if (a == b) df[a] += 4.0f * hi;
                                        else { df[a] += hi; df[b] += hi; }
                                    } else {
                                        uint16_t done = 0u;
                                        for (int a = 0; a < len; ++a) {
                                            if ((done >> a) & 1u) continue;
                                            const uint32_t id = c_ids[p0 + a];
                                            int m = 1;
                                            for (int b = a + 1; b < len; ++b) {
                                                if (c_ids[p0 + b] == id) {
                                                    done |= static_cast<uint16_t>(1u << b);
                                                    ++m;
                                                }
                                            }
                                            df[id] += hi * static_cast<float>(m * m);
                                        }
                                    }
                                }
                                df[flat_bias] += hi;
                                if constexpr (kHasSurplus) df[flat_bias + 1u + cs.disc_p] += hi;
                            }

                            const size_t pb0 = pair_stage_off[static_cast<size_t>(st)];
                            const size_t pb1 = pair_stage_off[static_cast<size_t>(st + 1)];
                            for (size_t k = pb0; k < pb1; ++k) {
                                const auto& cp = pairs_pcg[k];
                                const float p0 = predict_flat_local(ws, cp.local_canon[0], cp.dp[0]);
                                const float p1 = predict_flat_local(ws, cp.local_canon[1], cp.dp[1]);
                                const float margin = static_cast<float>(cp.sgn[0]) * p0 - static_cast<float>(cp.sgn[1]) * p1;
                                float lp = 0.0f, gp = 0.0f, hp = 0.0f;
                                pcg_pair_eval(margin, cp.dy_target, cp.weight, lp, gp, hp);
                                h_pair_arr[k] = hp;
                                const float g0  = gp * static_cast<float>(cp.sgn[0]);
                                const float g1  = -gp * static_cast<float>(cp.sgn[1]);
                                const int8_t c0 = cp.sgn[0];
                                const int8_t c1 = static_cast<int8_t>(-cp.sgn[1]);
                                for (int p = 0; p < kNumPatterns; ++p) {
                                    const uint32_t cid0 = hmap.pat_canon_off[static_cast<size_t>(p)] + cp.local_canon[0][p];
                                    const uint32_t cid1 = hmap.pat_canon_off[static_cast<size_t>(p)] + cp.local_canon[1][p];
                                    rs[cid0] -= g0;
                                    rs[cid1] -= g1;
                                    pr_c[2 * p]     = {cid0, c0};
                                    pr_c[2 * p + 1] = {cid1, c1};
                                }
                                for (int tid_t = 0; tid_t < kNumTypes; ++tid_t) {
                                    const int s0 = 2 * type_pat_off[static_cast<size_t>(tid_t)];
                                    const int s1 = 2 * type_pat_off[static_cast<size_t>(tid_t + 1)];
                                    const int len = s1 - s0;
                                    uint16_t done = 0u;
                                    for (int a = 0; a < len; ++a) {
                                        if ((done >> a) & 1u) continue;
                                        const uint32_t id = pr_c[s0 + a].first;
                                        int dc = pr_c[s0 + a].second;
                                        for (int b = a + 1; b < len; ++b) {
                                            if (pr_c[s0 + b].first == id) {
                                                done |= static_cast<uint16_t>(1u << b);
                                                dc += pr_c[s0 + b].second;
                                            }
                                        }
                                        if (dc != 0) df[id] += hp * static_cast<float>(dc * dc);
                                    }
                                }
                                const int dc_b = static_cast<int>(c0) + static_cast<int>(c1);
                                if (dc_b != 0) {
                                    rs[flat_bias] -= (g0 + g1);
                                    df[flat_bias] += hp * static_cast<float>(dc_b * dc_b);
                                }
                                if constexpr (kHasSurplus) {
                                    rs[flat_bias + 1u + cp.dp[0]] -= g0;
                                    rs[flat_bias + 1u + cp.dp[1]] -= g1;
                                    if (cp.dp[0] == cp.dp[1]) {
                                        if (dc_b != 0) df[flat_bias + 1u + cp.dp[0]] += hp * static_cast<float>(dc_b * dc_b);
                                    } else {
                                        df[flat_bias + 1u + cp.dp[0]] += hp;
                                        df[flat_bias + 1u + cp.dp[1]] += hp;
                                    }
                                }
                            }

                            const float* w_m2 = (st >= 2) ? (w_map.data() + static_cast<size_t>(st - 2) * flat_stride) : nullptr;
                            const float* w_p2 = (st + 2 < n_stages) ? (w_map.data() + static_cast<size_t>(st + 2) * flat_stride) : nullptr;
                            const float* w_m1 = (st >= 1) ? (w_map.data() + static_cast<size_t>(st - 1) * flat_stride) : nullptr;
                            const float* w_p1 = (st + 1 < n_stages) ? (w_map.data() + static_cast<size_t>(st + 1) * flat_stride) : nullptr;
                            const float deg_even = (w_m2 ? 1.0f : 0.0f) + (w_p2 ? 1.0f : 0.0f);
                            const float l_m1     = w_m1 ? lamodd_edge[static_cast<size_t>(st - 1)] : 0.0f;
                            const float l_p1     = w_p1 ? lamodd_edge[static_cast<size_t>(st)] : 0.0f;
                            const float deg_odd  = l_m1 + l_p1;
                            for (size_t c = 0u; c < C_c; ++c) {
                                const float vc = ws[c];
                                float reg_g = 0.0f; // w_map == w_prior so prior term grad is 0
                                const float l2e = lameven_c[c];
                                if (w_m2) reg_g += l2e * (vc - w_m2[c]);
                                if (w_p2) reg_g += l2e * (vc - w_p2[c]);
                                if (w_m1) reg_g += l_m1 * (vc - w_m1[c]);
                                if (w_p1) reg_g += l_p1 * (vc - w_p1[c]);
                                rs[c] -= reg_g;
                                df[c] += le[c] + deg_even * l2e + deg_odd;
                            }
                            df[flat_bias] += kBiasL2;
                            if constexpr (kHasSurplus) {
                                for (size_t k = 0u; k < S_surp; ++k) {
                                    const size_t j = flat_bias + 1u + k;
                                    const float vj = ws[j];
                                    float reg_g = 0.0f;
                                    if (w_m2) reg_g += s_le * (vj - w_m2[j]);
                                    if (w_p2) reg_g += s_le * (vj - w_p2[j]);
                                    if (w_m1) reg_g += l_m1 * (vj - w_m1[j]);
                                    if (w_p1) reg_g += l_p1 * (vj - w_p1[j]);
                                    rs[j] -= reg_g;
                                    df[j] += s_l2 + deg_even * s_le + deg_odd;
                                }
                            }
                        }
                    });

                    // Jacobi preconditioner & PCG init
                    std::vector<double> m_dot(static_cast<size_t>(n_threads), 0.0);
                    run_stage_parallel([&](int tid, int s0, int s1) {
                        double acc = 0.0;
                        const size_t off0 = static_cast<size_t>(s0) * flat_stride;
                        const size_t off1 = static_cast<size_t>(s1) * flat_stride;
                        for (size_t i = off0; i < off1; ++i) {
                            const float inv_d = 1.0f / std::max(mdiag[i], 1.0e-3f);
                            mdiag[i] = inv_d;
                            mz_vec[i] = inv_d * mr_vec[i];
                            mp_vec[i] = mz_vec[i];
                            acc += static_cast<double>(mr_vec[i]) * static_cast<double>(mz_vec[i]);
                        }
                        m_dot[static_cast<size_t>(tid)] = acc;
                    });
                    double m_rz = 0.0;
                    for (double v : m_dot) m_rz += v;

                    for (int it = 0; it < cfg.mlp_map_inner && m_rz > 1.0e-18; ++it) {
                        run_stage_parallel([&](int tid, int s0, int s1) {
                            double pAp_loc = 0.0;
                            for (int st = s0; st < s1; ++st) {
                                const float* ps  = mp_vec.data() + static_cast<size_t>(st) * flat_stride;
                                const float* le  = lam_eb.data() + static_cast<size_t>(st) * C_c;
                                float*       aps = mAp_vec.data() + static_cast<size_t>(st) * flat_stride;
                                std::fill(aps, aps + flat_stride, 0.0f);

                                const size_t b0 = stage_off[static_cast<size_t>(st)];
                                const size_t b1 = stage_off[static_cast<size_t>(st + 1)];
                                for (size_t i = b0; i < b1; ++i) {
                                    const auto& cs = samples[i];
                                    const float xp  = predict_flat_local(ps, cs.local_canon, cs.disc_p);
                                    const float hxp = h_arr[i] * xp;
                                    for (int p = 0; p < kNumPatterns; ++p) {
                                        aps[hmap.pat_canon_off[static_cast<size_t>(p)] + cs.local_canon[p]] += hxp;
                                    }
                                    aps[flat_bias] += hxp;
                                    if constexpr (kHasSurplus) aps[flat_bias + 1u + cs.disc_p] += hxp;
                                }
                                const size_t pb0 = pair_stage_off[static_cast<size_t>(st)];
                                const size_t pb1 = pair_stage_off[static_cast<size_t>(st + 1)];
                                for (size_t k = pb0; k < pb1; ++k) {
                                    const auto& cp = pairs_pcg[k];
                                    const float dp0 = predict_flat_local(ps, cp.local_canon[0], cp.dp[0]);
                                    const float dp1 = predict_flat_local(ps, cp.local_canon[1], cp.dp[1]);
                                    const float dm  = static_cast<float>(cp.sgn[0]) * dp0 - static_cast<float>(cp.sgn[1]) * dp1;
                                    const float hdm = h_pair_arr[k] * dm;
                                    const float a0  = hdm * static_cast<float>(cp.sgn[0]);
                                    const float a1  = -hdm * static_cast<float>(cp.sgn[1]);
                                    for (int p = 0; p < kNumPatterns; ++p) {
                                        aps[hmap.pat_canon_off[static_cast<size_t>(p)] + cp.local_canon[0][p]] += a0;
                                        aps[hmap.pat_canon_off[static_cast<size_t>(p)] + cp.local_canon[1][p]] += a1;
                                    }
                                    if (cp.sgn[0] != cp.sgn[1]) aps[flat_bias] += (a0 + a1);
                                    if constexpr (kHasSurplus) {
                                        aps[flat_bias + 1u + cp.dp[0]] += a0;
                                        aps[flat_bias + 1u + cp.dp[1]] += a1;
                                    }
                                }
                                const float* p_m2 = (st >= 2) ? (mp_vec.data() + static_cast<size_t>(st - 2) * flat_stride) : nullptr;
                                const float* p_p2 = (st + 2 < n_stages) ? (mp_vec.data() + static_cast<size_t>(st + 2) * flat_stride) : nullptr;
                                const float* p_m1 = (st >= 1) ? (mp_vec.data() + static_cast<size_t>(st - 1) * flat_stride) : nullptr;
                                const float* p_p1 = (st + 1 < n_stages) ? (mp_vec.data() + static_cast<size_t>(st + 1) * flat_stride) : nullptr;
                                const float l_m1  = p_m1 ? lamodd_edge[static_cast<size_t>(st - 1)] : 0.0f;
                                const float l_p1  = p_p1 ? lamodd_edge[static_cast<size_t>(st)] : 0.0f;
                                for (size_t c = 0u; c < C_c; ++c) {
                                    const float vc = ps[c];
                                    float reg_p = le[c] * vc;
                                    const float l2e = lameven_c[c];
                                    if (p_m2) reg_p += l2e * (vc - p_m2[c]);
                                    if (p_p2) reg_p += l2e * (vc - p_p2[c]);
                                    if (p_m1) reg_p += l_m1 * (vc - p_m1[c]);
                                    if (p_p1) reg_p += l_p1 * (vc - p_p1[c]);
                                    aps[c] += reg_p;
                                    pAp_loc += static_cast<double>(vc) * static_cast<double>(aps[c]);
                                }
                                aps[flat_bias] += kBiasL2 * ps[flat_bias];
                                pAp_loc += static_cast<double>(ps[flat_bias]) * static_cast<double>(aps[flat_bias]);
                                if constexpr (kHasSurplus) {
                                    for (size_t k = 0u; k < S_surp; ++k) {
                                        const size_t j = flat_bias + 1u + k;
                                        const float vj = ps[j];
                                        float reg_p = s_l2 * vj;
                                        if (p_m2) reg_p += s_le * (vj - p_m2[j]);
                                        if (p_p2) reg_p += s_le * (vj - p_p2[j]);
                                        if (p_m1) reg_p += l_m1 * (vj - p_m1[j]);
                                        if (p_p1) reg_p += l_p1 * (vj - p_p1[j]);
                                        aps[j] += reg_p;
                                        pAp_loc += static_cast<double>(vj) * static_cast<double>(aps[j]);
                                    }
                                }
                            }
                            m_dot[static_cast<size_t>(tid)] = pAp_loc;
                        });
                        double m_pAp = 0.0;
                        for (double v : m_dot) m_pAp += v;
                        if (m_pAp <= 1.0e-18 || !std::isfinite(m_pAp)) break;
                        const float alpha = static_cast<float>(m_rz / m_pAp);
                        run_stage_parallel([&](int tid, int s0, int s1) {
                            double rz_loc = 0.0;
                            const size_t off0 = static_cast<size_t>(s0) * flat_stride;
                            const size_t off1 = static_cast<size_t>(s1) * flat_stride;
                            for (size_t i = off0; i < off1; ++i) {
                                mdw_vec[i] += alpha * mp_vec[i];
                                mr_vec[i]  -= alpha * mAp_vec[i];
                                mz_vec[i]   = mdiag[i] * mr_vec[i];
                                rz_loc += static_cast<double>(mr_vec[i]) * static_cast<double>(mz_vec[i]);
                            }
                            m_dot[static_cast<size_t>(tid)] = rz_loc;
                        });
                        double m_rz_new = 0.0;
                        for (double v : m_dot) m_rz_new += v;
                        if (m_rz_new <= 1.0e-18 || !std::isfinite(m_rz_new)) break;
                        const float beta = static_cast<float>(m_rz_new / m_rz);
                        m_rz = m_rz_new;
                        run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                            const size_t off0 = static_cast<size_t>(s0) * flat_stride;
                            const size_t off1 = static_cast<size_t>(s1) * flat_stride;
                            for (size_t i = off0; i < off1; ++i) {
                                mp_vec[i] = mz_vec[i] + beta * mp_vec[i];
                            }
                        });
                    }

                    // Strict backtracking over {1.0, 0.5, 0.25, 0.125}
                    float applied_step = 0.0f;
                    bool bt_ok = false;
                    double map_obj_final = map_obj_init;
                    for (float step : {1.0f, 0.5f, 0.25f, 0.125f}) {
                        const float delta_step = step - applied_step;
                        run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                            const size_t off0 = static_cast<size_t>(s0) * flat_stride;
                            const size_t off1 = static_cast<size_t>(s1) * flat_stride;
                            for (size_t i = off0; i < off1; ++i) {
                                w_map[i] += delta_step * mdw_vec[i];
                            }
                        });
                        applied_step = step;
                        const double trial_obj = eval_map_objective(w_map);
                        if (std::isfinite(trial_obj) && trial_obj <= map_obj_init + 1.0e-9 * std::abs(map_obj_init)) {
                            map_obj_final = trial_obj;
                            bt_ok = true;
                            break;
                        }
                    }

                    double map_all_mae = baked_all_mae, map_close_mae = baked_close_mae, map_rare_close = baked_rare_close;
                    double map_pair_acc = 0.0;
                    if (bt_ok) {
                        eval_flat_val(w_map, map_all_mae, map_close_mae, map_rare_close);
                    }
                    // Safety guard: accept only if ValMAE or RareVal CloseMAE improves
                    const bool map_accepted = bt_ok && (
                        (map_all_mae < baked_all_mae && map_rare_close <= baked_rare_close + 0.005) ||
                        (map_rare_close < baked_rare_close && map_all_mae <= baked_all_mae + 0.002));
                    if (map_accepted) {
                        flat_baked = std::move(w_map);
                        rep.phase1_close_mae = map_close_mae;
                    } else {
                        map_all_mae    = baked_all_mae;
                        map_close_mae  = baked_close_mae;
                        map_rare_close = baked_rare_close;
                        map_obj_final  = map_obj_init;
                    }
                    // PairAcc on val_pairs
                    {
                        uint64_t p_ok = 0u, p_tot = 0u;
                        uint16_t e1[kNumPatterns], e2[kNumPatterns];
                        for (size_t i = 0u; i < val_pairs.size() && i < 4000u; ++i) {
                            const Sample32& s1 = at_merged(val_pairs[i]);
                            const Sample32& s2 = at_merged(val_pairs[i] + 1ULL);
                            const int ply = std::clamp<int>(static_cast<int>(s1.ply), 0, EvalT::kNumPlies - 1);
                            const int st_id = stage_of(ply);
                            EvalT::extract_indices(s1.P, s1.O, e1);
                            EvalT::extract_indices(s2.P, s2.O, e2);
                            const float* ws = flat_baked.data() + static_cast<size_t>(st_id) * flat_stride;
                            float p1 = ws[flat_bias], p2 = ws[flat_bias];
                            if constexpr (kHasSurplus) {
                                p1 += ws[flat_bias + 1u + static_cast<size_t>(bb::popcount(s1.P))];
                                p2 += ws[flat_bias + 1u + static_cast<size_t>(bb::popcount(s2.P))];
                            }
                            for (int p = 0; p < kNumPatterns; ++p) {
                                const uint32_t wo = tbl.w_off[static_cast<size_t>(p)];
                                p1 += ws[hmap.raw_to_canon[wo + e1[p]]];
                                p2 += ws[hmap.raw_to_canon[wo + e2[p]]];
                            }
                            const double sg1 = ((s1.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0 : 1.0;
                            const double sg2 = ((s2.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0 : 1.0;
                            const double dv  = sg1 * static_cast<double>(p1) - sg2 * static_cast<double>(p2);
                            if ((s1.root_q_q8 > s2.root_q_q8 && dv > 0.0) ||
                                (s2.root_q_q8 > s1.root_q_q8 && dv < 0.0)) ++p_ok;
                            ++p_tot;
                        }
                        map_pair_acc = p_tot ? (static_cast<double>(p_ok) / static_cast<double>(p_tot)) : 0.0;
                    }
                    const double map_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - map_t0).count();
                    std::printf("MLP-MAP-PCG: Loss %.4f -> %.4f | ValMAE=%.4f CloseValMAE=%.4f RareCloseMAE=%.4f PairAcc=%.4f accepted=%d (%.2fs)\n",
                                map_obj_init, map_obj_final, map_all_mae, map_close_mae, map_rare_close,
                                map_pair_acc, map_accepted ? 1 : 0, map_sec);
                }

                // Unfold final accepted flat canonical table to raw StageFP32 tables
                for (int st = 0; st < n_stages; ++st) {
                    const float* ws = flat_baked.data() + static_cast<size_t>(st) * flat_stride;
                    auto& dst = stages[static_cast<size_t>(st)];
                    for (int i = 0; i < kTotalStates; ++i) {
                        const uint32_t cid = hmap.raw_to_canon[static_cast<size_t>(i)];
                        dst.w[static_cast<size_t>(i)] = std::clamp(ws[cid], -31.5f, 31.5f);
                    }
                    dst.bias = std::clamp(ws[flat_bias], -31.5f, 31.5f);
                    if constexpr (kHasSurplus) {
                        for (int dp = 0; dp < kSurplusStates; ++dp) {
                            dst.surplus[static_cast<size_t>(dp)] = std::clamp(ws[flat_bias + 1u + static_cast<size_t>(dp)], -31.5f, 31.5f);
                        }
                    }
                }
            } else {
                // Losslessly fold shared 8c parents + D4-canonical children back to raw StageFP32 tables
                for (int st = 0; st < n_stages; ++st) {
                    const float* ws = w_vec.data() + static_cast<size_t>(st) * stride;
                    const float* wc = ws + C_p;
                    auto& dst = stages[static_cast<size_t>(st)];
                    for (int i = 0; i < kTotalStates; ++i) {
                        const uint32_t cid = hmap.raw_to_canon[static_cast<size_t>(i)];
                        float val = wc[cid];
                        if (use_hier) {
                            const uint16_t pid = hmap.child_to_parent[cid];
                            if (pid != HierParentMap::kNoParent) {
                                val += ws[pid] * hmap.parent_inv_share[pid];
                            }
                        }
                        dst.w[static_cast<size_t>(i)] = std::clamp(val, -31.5f, 31.5f);
                    }
                    dst.bias = std::clamp(ws[bias_off], -31.5f, 31.5f);
                    if constexpr (kHasSurplus) {
                        for (int dp = 0; dp < kSurplusStates; ++dp) {
                            dst.surplus[static_cast<size_t>(dp)] = std::clamp(ws[bias_off + 1u + static_cast<size_t>(dp)], -31.5f, 31.5f);
                        }
                    }
                    if constexpr (kHasGlobalFeats) {
                        for (int m = 0; m < kParityStates; ++m) {
                            dst.parity[static_cast<size_t>(m)] = std::clamp(ws[par_off + kParityCanon[static_cast<size_t>(m)]], -31.5f, 31.5f);
                        }
                        for (int k = 0; k < kPotMobStates; ++k) {
                            dst.potmob[static_cast<size_t>(k)] = std::clamp(ws[pot_off + static_cast<size_t>(k)], -31.5f, 31.5f);
                        }
                        for (int k = 0; k < kEdgeStabStates; ++k) {
                            dst.estab[static_cast<size_t>(k)] = std::clamp(ws[est_off + static_cast<size_t>(k)], -31.5f, 31.5f);
                        }
                    }
                }
            }
            hier_folded = true;
        } else {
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
                                    EoFmTrainer::band_schedule(mid22_of(st_id) >> 1).wdl_tau);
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
        } // end if (cfg.use_pcg) / else (AdamW)

        std::vector<double> p1_st_mae(static_cast<size_t>(n_stages), 0.0);
        rep.phase1_val = evaluate_val(false, &p1_st_mae);

        // ---------------------------------------------------------------------
        // Phase 2-FM (E28, v3 only): 5-type 8-cell + 4-global Folded-FM (k=16 or 8)
        //   with explicit diagonal subtraction, HL-Gauss 33-bin aux head,
        //   and exact diagonal folding into FP32 stages BEFORE Phase 1.5 QAT.
        // ---------------------------------------------------------------------
        std::unique_ptr<typename EvalT::FoldedFmTable>    built_fm16;
        std::unique_ptr<typename EvalT::FoldedFmTable8>   built_fm8;
        std::unique_ptr<typename EvalT::FoldedFmV2Head>   built_fm_v2_16;
        std::unique_ptr<typename EvalT::FoldedFmV2Head8>  built_fm_v2_8;
        std::unique_ptr<typename EvalT::DualScreluTable>    built_ds;
        std::unique_ptr<typename EvalT::DualScreluTable32>  built_ds32;
        std::unique_ptr<typename EvalT::DualScreluL2Head>   built_ds_l2;
        std::unique_ptr<typename EvalT::DualScreluPatExt32> built_ds_pat_ext;
        bool has_built_fm = false;
        bool has_built_ds = false;
        bool has_built_nl = false;
        auto ds_uses_exact_mob = [&]() noexcept -> bool {
            return (built_ds && built_ds->use_exact_mob != 0u) ||
                   (built_ds32 && built_ds32->use_exact_mob != 0u);
        };
        auto eval_built_fm_q3 = [&](int st_id, const uint16_t eff[kNumPatterns],
                                    uint8_t dp, uint8_t par_i, uint8_t pot_i, uint8_t est_i,
                                    uint8_t my_mob = 0u, uint8_t opp_mob = 0u) noexcept -> int32_t {
            if constexpr (EvalT::kPatternVer >= 3) {
                if (built_ds32) return EvalT::eval_dual_screlu_q3_from_eff(*built_ds32, st_id, eff, dp, par_i, pot_i, est_i, my_mob, opp_mob,
                                                                           built_ds_pat_ext.get(), built_ds_l2.get());
                if (built_ds)   return EvalT::eval_dual_screlu_q3_from_eff(*built_ds,   st_id, eff, dp, par_i, pot_i, est_i, my_mob, opp_mob);
                if (built_fm8)  return EvalT::eval_folded_fm_q3_from_eff(*built_fm8,  st_id, eff, dp, par_i, pot_i, est_i, built_fm_v2_8.get());
                if (built_fm16) return EvalT::eval_folded_fm_q3_from_eff(*built_fm16, st_id, eff, dp, par_i, pot_i, est_i, built_fm_v2_16.get());
            } else {
                (void)st_id; (void)eff; (void)dp; (void)par_i; (void)pot_i; (void)est_i; (void)my_mob; (void)opp_mob;
            }
            return 0;
        };
        if constexpr (EvalT::kPatternVer >= 3) {
            if (cfg.train_folded_fm && cfg.fm_epochs > 0 && !train_idx.empty()) {
                auto run_phase2_fm = [&](auto rank_tag) {
                constexpr int kRank    = decltype(rank_tag)::value;
                constexpr int kHalf    = kRank / 2;
                constexpr int kHDim    = 2 * kRank;
                constexpr int kFmTypes = EvalT::kFmNumTypes;
                const bool use_v2      = cfg.fm_v2_head;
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
                const uint32_t row_surplus = total_pat_canon;
                const uint32_t row_parity  = row_surplus + static_cast<uint32_t>(kSurplusStates);
                const uint32_t row_potmob  = row_parity  + static_cast<uint32_t>(kParityStates);
                const uint32_t row_estab   = row_potmob  + static_cast<uint32_t>(kPotMobStates);
                const uint32_t row_alpha   = row_estab   + static_cast<uint32_t>(kEdgeStabStates);
                const uint32_t row_bias    = row_alpha   + static_cast<uint32_t>(n_stages);
                const uint32_t row_gamma   = row_bias    + static_cast<uint32_t>(n_stages);
                const uint32_t row_beta    = row_gamma   + (use_v2 ? static_cast<uint32_t>(n_stages) : 0u);
                const uint32_t total_rows  = row_beta    + (use_v2 ? static_cast<uint32_t>(n_stages) : 0u);

                struct alignas(64) FmRow {
                    float    w[kRank]{};
                    float    m[kRank]{};
                    float    v[kRank]{};
                    uint32_t step = 0u;
                };
                std::vector<FmRow> fm_rows(total_rows);
                {
                    uint64_t rng_st = cfg.seed ^ 0xE28F417A9C135721ULL;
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
                    for (uint32_t r = 0u; r < row_alpha; ++r) {
                        for (int f = 0; f < kRank; ++f) fm_rows[r].w[f] = rand_n05();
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

                auto extract_fm_rows = [&](int st_id, const uint16_t eff[kNumPatterns],
                                           uint8_t dp, uint8_t par_i, uint8_t pot_i, uint8_t est_i,
                                           uint32_t out_rows[20]) noexcept {
                    constexpr auto kP = EvalT::kFmPatIdx;
                    int k = 0;
                    for (int i = 0;  i < 4;  ++i) out_rows[k++] = c8_off[0] + canon8_compact[0][EvalT::fast_mod_6561(eff[kP[static_cast<size_t>(i)]])];
                    for (int i = 4;  i < 8;  ++i) out_rows[k++] = c8_off[1] + canon8_compact[1][EvalT::fast_mod_6561(eff[kP[static_cast<size_t>(i)]])];
                    for (int i = 8;  i < 12; ++i) out_rows[k++] = c8_off[2] + canon8_compact[2][EvalT::fast_mod_6561(eff[kP[static_cast<size_t>(i)]])];
                    for (int i = 12; i < 14; ++i) out_rows[k++] = c8_off[3] + canon8_compact[3][EvalT::fast_mod_6561(eff[kP[static_cast<size_t>(i)]])];
                    for (int i = 14; i < 16; ++i) out_rows[k++] = c8_off[4] + canon8_compact[4][eff[kP[static_cast<size_t>(i)]]];
                    out_rows[16] = row_surplus + static_cast<uint32_t>(dp);
                    out_rows[17] = row_parity  + static_cast<uint32_t>(par_i);
                    out_rows[18] = row_potmob  + static_cast<uint32_t>(pot_i);
                    out_rows[19] = row_estab   + static_cast<uint32_t>(est_i);
                    (void)st_id;
                };

                struct FmRowGrad { uint32_t row; float g[kRank]; };
                struct FmHlGrad  { float h[kHDim]; float dl[kHlBins]; };
                std::vector<std::vector<FmRowGrad>> t_fm_grads(static_cast<size_t>(n_threads));
                std::vector<std::vector<FmHlGrad>>  t_hl_grads(static_cast<size_t>(n_threads));
                std::vector<uint32_t> fm_stamps(total_rows, 0u);
                std::vector<double>   fm_acc(static_cast<size_t>(total_rows) * kRank, 0.0);
                std::vector<uint32_t> fm_touched;
                fm_touched.reserve(8192u);
                uint32_t fm_gen = 0u;

                const size_t batches_per_ep = std::max<size_t>(1u, (train_idx.size() + step_sz - 1u) / step_sz);
                const size_t total_batches  = static_cast<size_t>(cfg.fm_epochs) * batches_per_ep;
                size_t global_batch = 0u;
                std::vector<uint64_t> fm_order;

                auto apply_fm_hl_updates = [&](float lr_cur, size_t bn_cur,
                                               const std::vector<std::vector<FmRowGrad>>* extra_fm_grads = nullptr) {
                    if (++fm_gen == 0u) {
                        std::fill(fm_stamps.begin(), fm_stamps.end(), 0u);
                        fm_gen = 1u;
                    }
                    fm_touched.clear();
                    auto ingest_fm_vec = [&](const std::vector<FmRowGrad>& vec) {
                        for (const auto& rec : vec) {
                            const uint32_t r = rec.row;
                            double* dst = fm_acc.data() + static_cast<size_t>(r) * kRank;
                            if (fm_stamps[r] != fm_gen) {
                                fm_stamps[r] = fm_gen;
                                for (int f = 0; f < kRank; ++f) dst[f] = static_cast<double>(rec.g[f]);
                                fm_touched.push_back(r);
                            } else {
                                for (int f = 0; f < kRank; ++f) dst[f] += static_cast<double>(rec.g[f]);
                            }
                        }
                    };
                    for (int t = 0; t < n_threads; ++t) {
                        ingest_fm_vec(t_fm_grads[static_cast<size_t>(t)]);
                    }
                    if (extra_fm_grads != nullptr) {
                        for (int t = 0; t < n_threads; ++t) {
                            ingest_fm_vec((*extra_fm_grads)[static_cast<size_t>(t)]);
                        }
                    }
                    const float inv_bn = 1.0f / static_cast<float>(std::max<size_t>(1u, bn_cur));
                    for (uint32_t r : fm_touched) {
                        auto& rw = fm_rows[r];
                        ++rw.step;
                        const float bc1_f = static_cast<float>(1.0 / (1.0 - std::pow(0.9, static_cast<double>(rw.step))));
                        const float bc2_f = static_cast<float>(1.0 / (1.0 - std::pow(0.999, static_cast<double>(rw.step))));
                        const bool is_alpha = (r >= row_alpha && r < row_bias);
                        const bool is_bias  = (r >= row_bias  && r < row_gamma);
                        const bool is_gamma = use_v2 && (r >= row_gamma && r < row_beta);
                        const bool is_beta  = use_v2 && (r >= row_beta);
                        const float wd      = is_bias ? 0.0f : cfg.fm_l2_reg;
                        const float lim     = is_bias ? 16.0f : (is_gamma ? 2.0f : ((is_alpha || is_beta) ? 4.0f : 1.984f));
                        const int f_lim     = is_gamma ? kHalf : kRank;
                        const double* gsrc  = fm_acc.data() + static_cast<size_t>(r) * kRank;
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

                auto forward_fm_only = [&](int st_id, const uint32_t frows[20],
                                           float S[kRank], float Q[kRank], float C[kHalf],
                                           float s_clamped[kRank]) noexcept -> float {
                    const uint32_t r_a  = row_alpha + static_cast<uint32_t>(st_id);
                    const uint32_t r_b  = row_bias  + static_cast<uint32_t>(st_id);
                    for (int f = 0; f < kRank; ++f) {
                        S[f] = fm_rows[r_b].w[f];
                        Q[f] = 0.0f;
                    }
                    if (use_v2) {
                        for (int jh = 0; jh < kHalf; ++jh) C[jh] = 0.0f;
                    }
                    for (int j = 0; j < 20; ++j) {
                        const float* vj = fm_rows[frows[j]].w;
                        for (int f = 0; f < kRank; ++f) {
                            const float vf = vj[f];
                            S[f] += vf;
                            Q[f] += vf * vf;
                        }
                        if (use_v2) {
                            for (int jh = 0; jh < kHalf; ++jh) {
                                C[jh] += vj[jh] * vj[jh + kHalf];
                            }
                        }
                    }
                    float y_a = 0.0f;
                    for (int f = 0; f < kRank; ++f) {
                        const float sc = std::clamp(S[f], -16.0f, 16.0f);
                        s_clamped[f] = sc;
                        y_a += fm_rows[r_a].w[f] * (sc * sc - Q[f]);
                    }
                    float fm_out = 0.5f * y_a;
                    if (use_v2) {
                        const float* g_w = fm_rows[row_gamma + static_cast<uint32_t>(st_id)].w;
                        const float* b_w = fm_rows[row_beta  + static_cast<uint32_t>(st_id)].w;
                        for (int jh = 0; jh < kHalf; ++jh) {
                            fm_out += g_w[jh] * (s_clamped[jh] * s_clamped[jh + kHalf] - C[jh]);
                        }
                        for (int f = 0; f < kRank; ++f) {
                            fm_out += b_w[f] * s_clamped[f];
                        }
                    }
                    return fm_out;
                };

                auto push_fm_backward = [&](std::vector<FmRowGrad>& fg_out, int st_id, const uint32_t frows[20],
                                            const float S[kRank], const float Q[kRank], const float C[kHalf],
                                            float g_val, const float* hl_S_ptr, const float* hl_Q_ptr,
                                            float s_clamped[kRank],
                                            const float (*own_gv)[kRank] = nullptr) {
                    const uint32_t r_a = row_alpha + static_cast<uint32_t>(st_id);
                    const uint32_t r_b = row_bias  + static_cast<uint32_t>(st_id);
                    float fm_out_tmp = 0.0f;
                    float g_alpha[kRank], g_S[kRank], g_Q[kRank];
                    float g_gamma[kHalf]{}, g_beta[kRank]{}, g_C[kHalf]{};
                    if (use_v2) {
                        const uint32_t r_g  = row_gamma + static_cast<uint32_t>(st_id);
                        const uint32_t r_bt = row_beta  + static_cast<uint32_t>(st_id);
                        detail::eval_fm_v2_loss_and_grads<kRank>(
                            S, Q, C, fm_rows[r_a].w, fm_rows[r_g].w, fm_rows[r_bt].w,
                            g_val, hl_S_ptr, hl_Q_ptr,
                            fm_out_tmp, s_clamped, g_alpha, g_gamma, g_beta, g_S, g_Q, g_C);
                        FmRowGrad gg{};  gg.row  = r_g;
                        FmRowGrad gbt{}; gbt.row = r_bt;
                        for (int jh = 0; jh < kHalf; ++jh) gg.g[jh] = g_gamma[jh];
                        for (int f = 0; f < kRank; ++f)   gbt.g[f] = g_beta[f];
                        fg_out.push_back(gg);
                        fg_out.push_back(gbt);
                    } else {
                        detail::eval_fm_loss_and_grads<kRank>(
                            S, Q, fm_rows[r_a].w, g_val, hl_S_ptr, hl_Q_ptr,
                            fm_out_tmp, s_clamped, g_alpha, g_S, g_Q);
                    }
                    FmRowGrad ga{}; ga.row = r_a;
                    FmRowGrad gb{}; gb.row = r_b;
                    for (int f = 0; f < kRank; ++f) {
                        ga.g[f] = g_alpha[f];
                        gb.g[f] = g_S[f];
                    }
                    fg_out.push_back(ga);
                    fg_out.push_back(gb);
                    for (int j = 0; j < 20; ++j) {
                        FmRowGrad gv{};
                        gv.row = frows[j];
                        const float* vj = fm_rows[gv.row].w;
                        for (int f = 0; f < kRank; ++f) {
                            gv.g[f] = g_S[f] + 2.0f * vj[f] * g_Q[f];
                        }
                        if (use_v2) {
                            for (int jh = 0; jh < kHalf; ++jh) {
                                gv.g[jh]         += vj[jh + kHalf] * g_C[jh];
                                gv.g[jh + kHalf] += vj[jh]         * g_C[jh];
                            }
                        }
                        if (own_gv != nullptr && j < 16) {
                            for (int f = 0; f < kRank; ++f) {
                                gv.g[f] += own_gv[j][f];
                            }
                        }
                        fg_out.push_back(gv);
                    }
                };

                for (int ep = 0; ep < cfg.fm_epochs; ++ep) {
                    build_epoch_order(fm_order);
                    for (size_t b0 = 0; b0 < fm_order.size(); b0 += step_sz) {
                        const size_t b1 = std::min(fm_order.size(), b0 + step_sz);
                        const size_t bn = b1 - b0;
                        const double prog = (total_batches > 1u)
                            ? (static_cast<double>(global_batch) / static_cast<double>(total_batches - 1u))
                            : 0.0;
                        const float cos_f = static_cast<float>(0.5 * (1.0 + std::cos(3.14159265358979323846 * prog)));
                        const float lr = cfg.fm_lr_end + (cfg.fm_lr_start - cfg.fm_lr_end) * cos_f;
                        ++global_batch;

                        trainer_pool->run([&](int tid) {
                            auto& fg_out = t_fm_grads[static_cast<size_t>(tid)];
                            auto& hg_out = t_hl_grads[static_cast<size_t>(tid)];
                            fg_out.clear();
                            hg_out.clear();
                            if (use_own) t_own_acc[static_cast<size_t>(tid)].clear();
                            const size_t s0 = b0 + (bn * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                            const size_t s1 = b0 + (bn * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                            uint16_t eff[kNumPatterns];
                            float g_grp[kNumGroups];
                            uint32_t frows[20];
                            for (size_t i = s0; i < s1; ++i) {
                                const uint64_t gidx = fm_order[i];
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
                                EvalT::extract_indices(s.P, s.O, eff);

                                const float pred_lin = forward_hpf_linear(st_id, eff, g_grp, dp, par_i, pot_i, est_i);
                                extract_fm_rows(st_id, eff, dp, par_i, pot_i, est_i, frows);

                                float S[kRank], Q[kRank], C[kHalf]{}, s_clamped[kRank];
                                const float fm_out_tmp = forward_fm_only(st_id, frows, S, Q, C, s_clamped);
                                const float pred = pred_lin + fm_out_tmp;
                                const float target_f = static_cast<float>(target_d);
                                const int bk = sample_ts_bound_kind(s);
                                if ((bk == 1 && pred >= target_f) || (bk == -1 && pred <= target_f)) continue;
                                const float g_val = wt * loss_grad_scalar(st_id, pred, target_f);

                                float aux_S[kRank]{}, aux_Q[kRank]{};
                                bool has_aux_sq = false;
                                if (use_hl) {
                                    FmHlGrad hgr{};
                                    float out_dh[kHDim]{};
                                    bool d_in_rng[kRank]{};
                                    for (int f = 0; f < kRank; ++f) {
                                        hgr.h[f] = s_clamped[f];
                                        const float raw_d = 0.5f * (s_clamped[f] * s_clamped[f] - Q[f]);
                                        d_in_rng[f] = (raw_d > -32.0f && raw_d < 32.0f);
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
                                        aux_Q[f] += -0.5f * dh_d;
                                    }
                                    has_aux_sq = true;
                                    hg_out.push_back(hgr);
                                }
                                float own_gv[16][kRank];
                                const float (*own_gv_ptr)[kRank] = nullptr;
                                if (use_own) {
                                    const Ownership16 own = ownership_at_merged(gidx);
                                    if (own.valid()) {
                                        const float* v_inst[16];
                                        for (int k = 0; k < 16; ++k) v_inst[k] = fm_rows[frows[k]].w;
                                        float own_S[kRank], own_Q[kRank];
                                        (void)detail::eval_fm_ownership_aux_loss_grad<kRank>(
                                            s_clamped, Q, v_inst, own, wt * cfg.fm_own_weight, own_ltbl,
                                            own_gw, own_gb, own_lw, own_lb, t_own_acc[static_cast<size_t>(tid)],
                                            own_S, own_Q, own_gv);
                                        for (int f = 0; f < kRank; ++f) {
                                            aux_S[f] += own_S[f];
                                            aux_Q[f] += own_Q[f];
                                        }
                                        has_aux_sq = true;
                                        own_gv_ptr = own_gv;
                                    }
                                }

                                push_fm_backward(fg_out, st_id, frows, S, Q, C, g_val,
                                                 has_aux_sq ? aux_S : nullptr,
                                                 has_aux_sq ? aux_Q : nullptr,
                                                 s_clamped, own_gv_ptr);
                            }
                        });

                        apply_fm_hl_updates(lr, bn);
                    }
                }

                // Phase 2.5 (E30-A): LP-FT Stage-3 Joint fine-tuning (D4-canonical linear + FM + HL-Gauss)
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
                    std::vector<std::vector<FmRowGrad>> t_fm_pair_grads;
                    if (do_jpair) {
                        t_jlin_pair_grads.assign(
                            static_cast<size_t>(n_threads),
                            std::vector<std::vector<JointLinGradRec>>(static_cast<size_t>(n_stages)));
                        t_fm_pair_grads.resize(static_cast<size_t>(n_threads));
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

                    const size_t j_total_batches = static_cast<size_t>(cfg.fm_joint_epochs) * batches_per_ep;
                    size_t j_global_batch = 0u;

                    for (int ep = 0; ep < cfg.fm_joint_epochs; ++ep) {
                        build_epoch_order(fm_order);
                        if (do_jpair) std::shuffle(jp_order.begin(), jp_order.end(), rng_);
                        size_t jp_cursor = 0u;
                        for (size_t b0 = 0; b0 < fm_order.size(); b0 += step_sz) {
                            const size_t b1 = std::min(fm_order.size(), b0 + step_sz);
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
                                auto& fg_out = t_fm_grads[static_cast<size_t>(tid)];
                                auto& hg_out = t_hl_grads[static_cast<size_t>(tid)];
                                fg_out.clear();
                                hg_out.clear();
                                if (use_own) t_own_acc[static_cast<size_t>(tid)].clear();
                                auto& jg_st = t_jlin_grads[static_cast<size_t>(tid)];
                                for (int st = 0; st < n_stages; ++st) jg_st[static_cast<size_t>(st)].clear();
                                if (do_jpair) {
                                    t_fm_pair_grads[static_cast<size_t>(tid)].clear();
                                    auto& jpg_st = t_jlin_pair_grads[static_cast<size_t>(tid)];
                                    for (int st = 0; st < n_stages; ++st) jpg_st[static_cast<size_t>(st)].clear();
                                }

                                const size_t s0 = b0 + (bn * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                                const size_t s1 = b0 + (bn * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                                uint16_t eff[kNumPatterns];
                                uint32_t frows[20];
                                for (size_t i = s0; i < s1; ++i) {
                                    const uint64_t gidx = fm_order[i];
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
                                    EvalT::extract_indices(s.P, s.O, eff);

                                    const float pred_lin = forward_joint_lin(st_id, eff, dp, par_i, pot_i, est_i);
                                    extract_fm_rows(st_id, eff, dp, par_i, pot_i, est_i, frows);

                                    float S[kRank], Q[kRank], C[kHalf]{}, s_clamped[kRank];
                                    const float fm_out_tmp = forward_fm_only(st_id, frows, S, Q, C, s_clamped);
                                    const float pred = pred_lin + fm_out_tmp;
                                    const float target_f = static_cast<float>(target_d);
                                    const int bk = sample_ts_bound_kind(s);
                                    if ((bk == 1 && pred >= target_f) || (bk == -1 && pred <= target_f)) continue;
                                    const float g_val = wt * loss_grad_scalar(st_id, pred, target_f);

                                    float aux_S[kRank]{}, aux_Q[kRank]{};
                                    bool has_aux_sq = false;
                                    if (use_hl) {
                                        FmHlGrad hgr{};
                                        float out_dh[kHDim]{};
                                        bool d_in_rng[kRank]{};
                                        for (int f = 0; f < kRank; ++f) {
                                            hgr.h[f] = s_clamped[f];
                                            const float raw_d = 0.5f * (s_clamped[f] * s_clamped[f] - Q[f]);
                                            d_in_rng[f] = (raw_d > -32.0f && raw_d < 32.0f);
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
                                            aux_Q[f] += -0.5f * dh_d;
                                        }
                                        has_aux_sq = true;
                                        hg_out.push_back(hgr);
                                    }
                                    float own_gv[16][kRank];
                                    const float (*own_gv_ptr)[kRank] = nullptr;
                                    if (use_own) {
                                        const Ownership16 own = ownership_at_merged(gidx);
                                        if (own.valid()) {
                                            const float* v_inst[16];
                                            for (int k = 0; k < 16; ++k) v_inst[k] = fm_rows[frows[k]].w;
                                            float own_S[kRank], own_Q[kRank];
                                            (void)detail::eval_fm_ownership_aux_loss_grad<kRank>(
                                                s_clamped, Q, v_inst, own, wt * cfg.fm_own_weight, own_ltbl,
                                                own_gw, own_gb, own_lw, own_lb, t_own_acc[static_cast<size_t>(tid)],
                                                own_S, own_Q, own_gv);
                                            for (int f = 0; f < kRank; ++f) {
                                                aux_S[f] += own_S[f];
                                                aux_Q[f] += own_Q[f];
                                            }
                                            has_aux_sq = true;
                                            own_gv_ptr = own_gv;
                                        }
                                    }

                                    push_fm_backward(fg_out, st_id, frows, S, Q, C, g_val,
                                                     has_aux_sq ? aux_S : nullptr,
                                                     has_aux_sq ? aux_Q : nullptr,
                                                     s_clamped, own_gv_ptr);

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
                                    auto& fpg_out = t_fm_pair_grads[static_cast<size_t>(tid)];
                                    auto& jpg_st  = t_jlin_pair_grads[static_cast<size_t>(tid)];
                                    const size_t jp_sz = jp_order.size();
                                    const size_t pk0 = (n_pr * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                                    const size_t pk1 = (n_pr * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                                    uint16_t e1[kNumPatterns], e2[kNumPatterns];
                                    uint32_t fr1[20], fr2[20];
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
                                        EvalT::extract_indices(s1.P, s1.O, e1);
                                        EvalT::extract_indices(s2.P, s2.O, e2);

                                        extract_fm_rows(st_id, e1, dp1, pa1, po1, es1, fr1);
                                        extract_fm_rows(st_id, e2, dp2, pa2, po2, es2, fr2);
                                        float S1[kRank], Q1[kRank], C1[kHalf]{}, sc1[kRank];
                                        float S2[kRank], Q2[kRank], C2[kHalf]{}, sc2[kRank];
                                        const float fm1 = forward_fm_only(st_id, fr1, S1, Q1, C1, sc1);
                                        const float fm2 = forward_fm_only(st_id, fr2, S2, Q2, C2, sc2);
                                        const float p1  = forward_joint_lin(st_id, e1, dp1, pa1, po1, es1) + fm1;
                                        const float p2  = forward_joint_lin(st_id, e2, dp2, pa2, po2, es2) + fm2;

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
                                                EoFmTrainer::band_schedule(mid22_of(st_id) >> 1).wdl_tau);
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

                                        push_fm_backward(fpg_out, st_id, fr1, S1, Q1, C1, gp1, nullptr, nullptr, sc1);
                                        push_fm_backward(fpg_out, st_id, fr2, S2, Q2, C2, gp2, nullptr, nullptr, sc2);
                                    }
                                }
                            });

                            apply_fm_hl_updates(lr_fm, bn, (n_pr > 0u) ? &t_fm_pair_grads : nullptr);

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

                // Evaluate per-stage FM validation MAE for stage gating
                std::vector<double> fm_st_abs(static_cast<size_t>(n_stages), 0.0);
                std::vector<uint64_t> fm_st_n(static_cast<size_t>(n_stages), 0u);
                if (!val_cache.empty()) {
                    struct FmValAcc { std::vector<double> abs; std::vector<uint64_t> cnt; };
                    std::vector<FmValAcc> t_vacc(static_cast<size_t>(n_threads));
                    for (auto& va : t_vacc) {
                        va.abs.assign(static_cast<size_t>(n_stages), 0.0);
                        va.cnt.assign(static_cast<size_t>(n_stages), 0u);
                    }
                    const size_t vc_n = val_cache.size();
                    trainer_pool->run([&](int tid) {
                        auto& va = t_vacc[static_cast<size_t>(tid)];
                        float g_grp[kNumGroups];
                        uint32_t frows[20];
                        const size_t i0 = (vc_n * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                        const size_t i1 = (vc_n * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                        for (size_t i = i0; i < i1; ++i) {
                            const auto& vc = val_cache[i];
                            const int st_id = static_cast<int>(vc.stage);
                            const float pred_lin = forward_hpf_linear(
                                st_id, vc.eff, g_grp, vc.dp, vc.pmask, vc.pot_i, vc.stab_i);
                            extract_fm_rows(st_id, vc.eff, vc.dp, kParityCanon[vc.pmask], vc.pot_i, vc.stab_i, frows);
                            float S[kRank], Q[kRank], C[kHalf]{}, s_clamped[kRank];
                            const float fm_out = forward_fm_only(st_id, frows, S, Q, C, s_clamped);
                            const double err = std::abs(static_cast<double>(pred_lin + fm_out) - vc.target);
                            va.abs[static_cast<size_t>(st_id)] += err;
                            va.cnt[static_cast<size_t>(st_id)] += 1u;
                        }
                    });
                    for (int t = 0; t < n_threads; ++t) {
                        for (int st = 0; st < n_stages; ++st) {
                            fm_st_abs[static_cast<size_t>(st)] += t_vacc[static_cast<size_t>(t)].abs[static_cast<size_t>(st)];
                            fm_st_n[static_cast<size_t>(st)]   += t_vacc[static_cast<size_t>(t)].cnt[static_cast<size_t>(st)];
                        }
                    }
                }
                double tot_fm_abs = 0.0;
                uint64_t tot_fm_n = 0u;
                std::vector<uint8_t> st_en(static_cast<size_t>(n_stages), 0u);
                int en_cnt = 0;
                for (int st = 0; st < n_stages; ++st) {
                    tot_fm_abs += fm_st_abs[static_cast<size_t>(st)];
                    tot_fm_n   += fm_st_n[static_cast<size_t>(st)];
                    const double st_mae = (fm_st_n[static_cast<size_t>(st)] > 0u)
                        ? (fm_st_abs[static_cast<size_t>(st)] / static_cast<double>(fm_st_n[static_cast<size_t>(st)]))
                        : 1e9;
                    if (fm_st_n[static_cast<size_t>(st)] > 0u && st_mae <= p1_st_mae[static_cast<size_t>(st)] + 0.001) {
                        st_en[static_cast<size_t>(st)] = 1u;
                        ++en_cnt;
                    } else {
                        for (int f = 0; f < kRank; ++f) {
                            fm_rows[row_alpha + static_cast<uint32_t>(st)].w[f] = 0.0f;
                            fm_rows[row_bias  + static_cast<uint32_t>(st)].w[f] = 0.0f;
                            if (use_v2) {
                                fm_rows[row_gamma + static_cast<uint32_t>(st)].w[f] = 0.0f;
                                fm_rows[row_beta  + static_cast<uint32_t>(st)].w[f] = 0.0f;
                            }
                        }
                        if (do_joint) apply_jlin_to_stage(st, true);
                    }
                }
                rep.fm_stages_enabled = en_cnt;
                rep.fm_val_mae_discs  = (tot_fm_n > 0u) ? (tot_fm_abs / static_cast<double>(tot_fm_n)) : 0.0;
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
                            uint32_t frows[20];
                            float S[kRank], Q[kRank], C[kHalf]{}, sc[kRank];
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
                                EvalT::extract_indices(s.P, s.O, eff);
                                extract_fm_rows(st_id, eff, dp, par_i, pot_i, est_i, frows);
                                (void)forward_fm_only(st_id, frows, S, Q, C, sc);
                                for (int k = 0; k < 16; ++k) v_inst[k] = fm_rows[frows[k]].w;
                                sum_m += detail::eval_fm_ownership_aux_loss_grad<kRank>(
                                    sc, Q, v_inst, own, 0.0f, own_ltbl,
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

                if (en_cnt > 0) {
                    auto fm_ptr = std::make_unique<typename EvalT::template FoldedFmTableT<kRank>>();
                    auto& fm = *fm_ptr;
                    fm.enabled = 1u;
                    for (int st = 0; st < n_stages; ++st) fm.stage_enabled[st] = st_en[static_cast<size_t>(st)];

                    auto q_v = [](float x) noexcept -> int8_t {
                        return static_cast<int8_t>(std::clamp<long>(
                            std::lround(static_cast<double>(x) * EvalT::kFmScaleV), -127L, 127L));
                    };
                    for (int ft = 0; ft < kFmTypes; ++ft) {
                        for (int s = 0; s < EvalT::kFmStatesPerType; ++s) {
                            const uint32_t r = c8_off[static_cast<size_t>(ft)] + canon8_compact[static_cast<size_t>(ft)][static_cast<size_t>(s)];
                            for (int f = 0; f < kRank; ++f) fm.v_pat[ft][s][f] = q_v(fm_rows[r].w[f]);
                        }
                    }
                    for (int dp = 0; dp < kSurplusStates; ++dp) {
                        for (int f = 0; f < kRank; ++f) fm.v_surplus[dp][f] = q_v(fm_rows[row_surplus + static_cast<uint32_t>(dp)].w[f]);
                    }
                    for (int m = 0; m < kParityStates; ++m) {
                        for (int f = 0; f < kRank; ++f) fm.v_parity[m][f] = q_v(fm_rows[row_parity + static_cast<uint32_t>(kParityCanon[m])].w[f]);
                    }
                    for (int k = 0; k < kPotMobStates; ++k) {
                        for (int f = 0; f < kRank; ++f) fm.v_potmob[k][f] = q_v(fm_rows[row_potmob + static_cast<uint32_t>(k)].w[f]);
                    }
                    for (int k = 0; k < kEdgeStabStates; ++k) {
                        for (int f = 0; f < kRank; ++f) fm.v_estab[k][f] = q_v(fm_rows[row_estab + static_cast<uint32_t>(k)].w[f]);
                    }
                    for (int st = 0; st < n_stages; ++st) {
                        for (int f = 0; f < kRank; ++f) {
                            fm.alpha[st][f] = static_cast<int16_t>(std::clamp<long>(
                                std::lround(static_cast<double>(fm_rows[row_alpha + static_cast<uint32_t>(st)].w[f]) * EvalT::kFmScaleAlpha),
                                -4096L, 4096L));
                            fm.fm_bias[st][f] = static_cast<int16_t>(std::clamp<long>(
                                std::lround(static_cast<double>(fm_rows[row_bias + static_cast<uint32_t>(st)].w[f]) * EvalT::kFmScaleV),
                                -1024L, 1024L));
                        }
                    }
                    EvalT::symmetrize_folded_fm(fm);

                    std::unique_ptr<typename EvalT::template FoldedFmV2HeadT<kRank>> v2_ptr;
                    if (use_v2) {
                        v2_ptr = std::make_unique<typename EvalT::template FoldedFmV2HeadT<kRank>>();
                        v2_ptr->enabled = 1u;
                        for (int st = 0; st < n_stages; ++st) {
                            auto& sv2 = v2_ptr->stages[st];
                            const auto& g_row = fm_rows[row_gamma + static_cast<uint32_t>(st)];
                            const auto& b_row = fm_rows[row_beta  + static_cast<uint32_t>(st)];
                            for (int jh = 0; jh < kHalf; ++jh) {
                                sv2.gamma[jh] = static_cast<int16_t>(std::clamp<long>(
                                    std::lround(static_cast<double>(g_row.w[jh]) * EvalT::kFmScaleGamma),
                                    -4096L, 4096L));
                            }
                            for (int f = 0; f < kRank; ++f) {
                                sv2.beta[f] = static_cast<int16_t>(std::clamp<long>(
                                    std::lround(static_cast<double>(b_row.w[f]) * EvalT::kFmScaleBeta),
                                    -4096L, 4096L));
                            }
                        }
                    }

                    // Exact diagonal (+ cross-diagonal when v2) folding using quantized FoldedFmTable into FP32 stages
                    trainer_pool->run([&](int tid) {
                        std::vector<float> diag8(static_cast<size_t>(EvalT::kFmStatesPerType), 0.0f);
                        float a_q[kRank]{};
                        float g_q[kHalf]{};
                        for (int st = tid; st < n_stages; st += n_threads) {
                            if (fm.stage_enabled[st] == 0u) continue;
                            for (int f = 0; f < kRank; ++f) {
                                a_q[f] = static_cast<float>(fm.alpha[st][f]) / EvalT::kFmScaleAlpha;
                            }
                            if (v2_ptr) {
                                for (int jh = 0; jh < kHalf; ++jh) {
                                    g_q[jh] = static_cast<float>(v2_ptr->stages[st].gamma[jh]) / EvalT::kFmScaleGamma;
                                }
                            }
                            auto& dst_st = stages[static_cast<size_t>(st)];
                            for (int ft = 0; ft < kFmTypes; ++ft) {
                                const int pat_tid = EvalT::kFmSrcType[static_cast<size_t>(ft)];
                                const auto& ts    = tbl.types[static_cast<size_t>(pat_tid)];
                                for (int s8 = 0; s8 < EvalT::kFmStatesPerType; ++s8) {
                                    float vq[kRank];
                                    float dsum = 0.0f;
                                    for (int f = 0; f < kRank; ++f) {
                                        vq[f] = static_cast<float>(fm.v_pat[ft][s8][f]) / EvalT::kFmScaleV;
                                        dsum += a_q[f] * vq[f] * vq[f];
                                    }
                                    float diag = 0.5f * dsum;
                                    if (v2_ptr) {
                                        for (int jh = 0; jh < kHalf; ++jh) {
                                            diag += g_q[jh] * vq[jh] * vq[jh + kHalf];
                                        }
                                    }
                                    diag8[static_cast<size_t>(s8)] = diag;
                                }
                                float* wp = dst_st.w.data() + ts.w_offset;
                                for (uint32_t e = 0u; e < ts.state_count; ++e) {
                                    const uint32_t idx8 = EvalT::fast_mod_6561(static_cast<uint16_t>(e));
                                    wp[e] = std::clamp(wp[e] - diag8[idx8], -31.5f, 31.5f);
                                }
                            }
                            auto fold_global = [&](auto& dst_arr, const auto& v_arr, int n_st) {
                                for (int k = 0; k < n_st; ++k) {
                                    float vq[kRank];
                                    float dsum = 0.0f;
                                    for (int f = 0; f < kRank; ++f) {
                                        vq[f] = static_cast<float>(v_arr[k][f]) / EvalT::kFmScaleV;
                                        dsum += a_q[f] * vq[f] * vq[f];
                                    }
                                    float diag = 0.5f * dsum;
                                    if (v2_ptr) {
                                        for (int jh = 0; jh < kHalf; ++jh) {
                                            diag += g_q[jh] * vq[jh] * vq[jh + kHalf];
                                        }
                                    }
                                    dst_arr[static_cast<size_t>(k)] = std::clamp(
                                        dst_arr[static_cast<size_t>(k)] - diag, -31.5f, 31.5f);
                                }
                            };
                            fold_global(dst_st.surplus, fm.v_surplus, kSurplusStates);
                            fold_global(dst_st.parity,  fm.v_parity,  kParityStates);
                            fold_global(dst_st.potmob,  fm.v_potmob,  kPotMobStates);
                            fold_global(dst_st.estab,   fm.v_estab,   kEdgeStabStates);
                        }
                    });
                    if constexpr (kRank == 8) {
                        built_fm8 = std::move(fm_ptr);
                        if (v2_ptr) built_fm_v2_8 = std::move(v2_ptr);
                    } else {
                        built_fm16 = std::move(fm_ptr);
                        if (v2_ptr) built_fm_v2_16 = std::move(v2_ptr);
                    }
                    has_built_fm = true;
                }
                };
                if (cfg.fm_rank == 8) run_phase2_fm(std::integral_constant<int, 8>{});
                else                  run_phase2_fm(std::integral_constant<int, 16>{});
            } else if (cfg.train_dual_screlu && cfg.fm_epochs > 0 && !train_idx.empty()) {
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
                                                EoFmTrainer::band_schedule(mid22_of(st_id) >> 1).wdl_tau);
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
                        uint32_t frows[34];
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
                        if (use_mob) {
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
                            uint32_t frows[34];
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
                                for (int k = 0; k < 16; ++k) v_inst[k] = ds_rows[frows[k]].w;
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

                if (en_cnt > 0) {
                    using DsTableT = std::conditional_t<kRank == 32,
                                                        typename EvalT::DualScreluTable32,
                                                        typename EvalT::DualScreluTable>;
                    auto ds_ptr = std::make_unique<DsTableT>();
                    auto& ds = *ds_ptr;
                    ds.enabled       = 1u;
                    ds.use_exact_mob = use_mob ? 1u : 0u;
                    for (int st = 0; st < n_stages; ++st) ds.stage_enabled[st] = st_en[static_cast<size_t>(st)];

                    auto q_v = [](float x) noexcept -> int8_t {
                        return static_cast<int8_t>(std::clamp<long>(
                            std::lround(static_cast<double>(x) * EvalT::kFmScaleV), -127L, 127L));
                    };
                    for (int ft = 0; ft < kFmTypes; ++ft) {
                        for (int s = 0; s < EvalT::kFmStatesPerType; ++s) {
                            const uint32_t r = c8_off[static_cast<size_t>(ft)] + canon8_compact[static_cast<size_t>(ft)][static_cast<size_t>(s)];
                            for (int f = 0; f < kRank; ++f) ds.v_pat[ft][s][f] = q_v(ds_rows[r].w[f]);
                        }
                    }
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
                        if (use_mob) {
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
                    EvalT::symmetrize_dual_screlu(ds);
                    if constexpr (kRank == 32) {
                        built_ds32 = std::move(ds_ptr);
                        if constexpr (EvalT::kPatternVer == 3) {
                            if (use_pat8) {
                                auto ext_ptr = std::make_unique<typename EvalT::DualScreluPatExt32>();
                                ext_ptr->enabled = 1u;
                                for (int et = 0; et < kExtTypes; ++et) {
                                    for (int s = 0; s < EvalT::kFmStatesPerType; ++s) {
                                        const uint32_t r = ext_off[static_cast<size_t>(et)] + ext_compact[static_cast<size_t>(et)][static_cast<size_t>(s)];
                                        for (int f = 0; f < 32; ++f) {
                                            ext_ptr->v_pat_ext[et][s][f] = q_v(ds_rows[r].w[f]);
                                        }
                                    }
                                }
                                EvalT::symmetrize_dual_screlu_pat_ext(*ext_ptr);
                                built_ds_pat_ext = std::move(ext_ptr);
                            }
                        }
                        if (use_l2) {
                            auto l2_ptr = std::make_unique<typename EvalT::DualScreluL2Head>();
                            l2_ptr->enabled = 1u;
                            for (int st = 0; st < n_stages; ++st) {
                                l2_ptr->stage_enabled[st] = st_en[static_cast<size_t>(st)];
                                if (st_en[static_cast<size_t>(st)] == 0u) continue;
                                const auto& src = ds_l2[static_cast<size_t>(st)];
                                auto& dst = l2_ptr->stages[st];
                                for (int j = 0; j < 16; ++j) {
                                    for (int i = 0; i < 64; ++i) {
                                        dst.w1[j][i] = static_cast<int8_t>(std::clamp<long>(
                                            std::lround(static_cast<double>(src.w1[j][i]) * EvalT::kFmScaleV), -127L, 127L));
                                    }
                                    dst.b1[j] = static_cast<int16_t>(std::clamp<long>(
                                        std::lround(static_cast<double>(src.b1[j]) * EvalT::kFmScaleV), -1024L, 1024L));
                                    dst.w2[j] = static_cast<int16_t>(std::clamp<long>(
                                        std::lround(static_cast<double>(src.w2[j]) * EvalT::kFmScaleAlpha), -4096L, 4096L));
                                }
                            }
                            built_ds_l2 = std::move(l2_ptr);
                        }
                    } else {
                        built_ds = std::move(ds_ptr);
                    }
                    has_built_ds = true;
                }
                };
                if (cfg.ds_rank == 32) run_phase2_ds(std::integral_constant<int, 32>{});
                else                   run_phase2_ds(std::integral_constant<int, 16>{});
            }
        }
        has_built_nl = has_built_fm || has_built_ds;

        // ---------------------------------------------------------------------
        // Phase 1.5 (E22-A, v3 only):
        //   Step A: Per-stage 3-group power-of-2 shift selection (q9995 <= 126/Q)
        //   Step B: Fine-60 D4-canonical single-layer STE QAT
        //           (one-way leaky Clipped-STE + soft range penalty + FP32 anchor + Fake-Quant PairRank)
        // ---------------------------------------------------------------------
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
                    const bool reuse_obs = cfg.use_pcg && (lifted_child_obs_cnt.size() == static_cast<size_t>(n_stages) * C_c);
                    std::vector<std::vector<uint8_t>> visited;
                    if (!reuse_obs) {
                        visited.assign(static_cast<size_t>(n_stages), std::vector<uint8_t>(C_c, 0u));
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
                    }
                    trainer_pool->run([&](int tid) {
                        std::vector<float> vals;
                        vals.reserve(C_c / 2u);
                        for (int st = tid; st < n_stages; st += n_threads) {
                            const uint32_t* obs_st = reuse_obs ? (lifted_child_obs_cnt.data() + static_cast<size_t>(st) * C_c) : nullptr;
                            const uint8_t*  vis_st = reuse_obs ? nullptr : visited[static_cast<size_t>(st)].data();
                            const auto& sw  = stages[static_cast<size_t>(st)].w;
                            for (int g = 0; g < 3; ++g) {
                                vals.clear();
                                for (uint32_t cid = 0u; cid < C_c; ++cid) {
                                    const bool is_vis = reuse_obs ? (obs_st[cid] > 0u) : (vis_st[cid] != 0u);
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

                    const bool use_compact_qat = cfg.use_pcg && !lifted_samples.empty() && !has_built_ds && !use_qat_jitter;
                    const bool use_compact_qpair = cfg.use_pcg && !cfg.use_rcr_pair && !lifted_pairs.empty() && (cfg.pcg_pair_weight > 0.0f) && !has_built_ds;
                    std::vector<uint32_t> q_sorder, q_srec, q_sold;
                    if (use_compact_qat) {
                        q_sorder.resize(lifted_samples.size());
                        for (size_t i = 0; i < lifted_samples.size(); ++i) {
                            q_sorder[i] = static_cast<uint32_t>(i);
                            if (cfg.recent_ratio > 0.0f) {
                                if ((lifted_samples[i].is_endgame & 2u) != 0u) q_srec.push_back(static_cast<uint32_t>(i));
                                else                                           q_sold.push_back(static_cast<uint32_t>(i));
                            }
                        }
                    }
                    std::vector<uint32_t> q_cporder;
                    if (use_compact_qpair) {
                        q_cporder.resize(lifted_pairs.size());
                        for (size_t i = 0; i < lifted_pairs.size(); ++i) q_cporder[i] = static_cast<uint32_t>(i);
                    }
                    std::vector<uint64_t> q_porder;
                    if (!use_compact_qpair) q_porder = train_pairs;
                    size_t q_pair_cursor = 0u;
                    const size_t q_ep_n = use_compact_qat ? lifted_samples.size() : train_idx.size();
                    const size_t q_batches_per_ep = (q_ep_n + step_sz - 1u) / step_sz;
                    const size_t q_total_batches = std::max<size_t>(1u, static_cast<size_t>(cfg.qat_epochs) * q_batches_per_ep);
                    size_t q_global_batch = 0u;
                    const float q_pair_ratio = (cfg.pcg_pair_weight > 0.0f) ? (cfg.qat_pair_weight / cfg.pcg_pair_weight) : 0.0f;

                    for (int ep = 0; ep < cfg.qat_epochs; ++ep) {
                        if (use_compact_qat) {
                            if (cfg.recent_ratio > 0.0f && !q_srec.empty() && !q_sold.empty()) {
                                std::shuffle(q_srec.begin(), q_srec.end(), rng_);
                                std::shuffle(q_sold.begin(), q_sold.end(), rng_);
                                const size_t tot = lifted_samples.size();
                                const size_t n_rec = std::clamp<size_t>(
                                    static_cast<size_t>(std::llround(static_cast<double>(cfg.recent_ratio) * static_cast<double>(tot))),
                                    1u, tot - 1u);
                                const size_t n_old = tot - n_rec;
                                q_sorder.resize(tot);
                                for (size_t k = 0; k < n_rec; ++k) q_sorder[k] = q_srec[k % q_srec.size()];
                                for (size_t k = 0; k < n_old; ++k) q_sorder[n_rec + k] = q_sold[k % q_sold.size()];
                                std::shuffle(q_sorder.begin(), q_sorder.end(), rng_);
                            } else {
                                std::shuffle(q_sorder.begin(), q_sorder.end(), rng_);
                            }
                        } else {
                            build_epoch_order(order);
                        }
                        if (use_compact_qpair) {
                            std::shuffle(q_cporder.begin(), q_cporder.end(), rng_);
                        } else if (!q_porder.empty()) {
                            std::shuffle(q_porder.begin(), q_porder.end(), rng_);
                        }
                        q_pair_cursor = 0u;

                        const size_t q_ord_sz = use_compact_qat ? q_sorder.size() : order.size();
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

                            const size_t q_psz = use_compact_qpair ? q_cporder.size() : q_porder.size();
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
                                if (use_compact_qat) {
                                    for (size_t i = s0; i < s1; ++i) {
                                        const auto& cs = lifted_samples[q_sorder[i]];
                                        const int st_id = static_cast<int>(cs.stage);
                                        const int dp = std::clamp<int>(static_cast<int>(cs.disc_p), 0, kSurplusStates - 1);
                                        const float pred = forward_qat_canon(st_id, cs.local_canon, dp,
                                                                             cs.parity_idx, cs.potmob_idx, cs.estab_idx);
                                        const float g_val = cs.base_weight * loss_grad_scalar(st_id, pred, cs.target);
                                        auto& out = by_st[static_cast<size_t>(st_id)];
                                        const uint8_t st8 = cs.stage;
                                        out.push_back(QatGradRec{st8, 5u, 0u, g_val});
                                        out.push_back(QatGradRec{st8, 1u, static_cast<uint32_t>(dp), g_val});
                                        out.push_back(QatGradRec{st8, 2u, static_cast<uint32_t>(cs.parity_idx), g_val});
                                        out.push_back(QatGradRec{st8, 3u, static_cast<uint32_t>(cs.potmob_idx), g_val});
                                        out.push_back(QatGradRec{st8, 4u, static_cast<uint32_t>(cs.estab_idx), g_val});
                                        for (int p = 0; p < kNumPatterns; ++p) {
                                            const uint32_t cid = qat_pat_canon_off[static_cast<size_t>(p)] + cs.local_canon[p];
                                            out.push_back(QatGradRec{st8, 0u, cid, g_val});
                                        }
                                    }
                                } else {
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
                                    if (use_compact_qpair) {
                                        for (size_t k = pk0; k < pk1; ++k) {
                                            const auto& cp = lifted_pairs[q_cporder[(batch_pair_cursor + k) % q_psz]];
                                            const int st_id = static_cast<int>(cp.stage);
                                            const int dp1 = std::clamp<int>(static_cast<int>(cp.dp[0]), 0, kSurplusStates - 1);
                                            const int dp2 = std::clamp<int>(static_cast<int>(cp.dp[1]), 0, kSurplusStates - 1);
                                            const float p1 = forward_qat_canon(st_id, cp.local_canon[0], dp1, cp.par[0], cp.pot[0], cp.est[0]);
                                            const float p2 = forward_qat_canon(st_id, cp.local_canon[1], dp2, cp.par[1], cp.pot[1], cp.est[1]);
                                            const float sg1 = static_cast<float>(cp.sgn[0]);
                                            const float sg2 = static_cast<float>(cp.sgn[1]);
                                            const float pw  = cp.weight * q_pair_ratio;
                                            float gp1 = 0.0f, gp2 = 0.0f;
                                            if (cfg.pcg_pair_bounded) {
                                                const float margin = sg1 * p1 - sg2 * p2;
                                                float ploss = 0.0f, pg = 0.0f, ph = 0.0f;
                                                eval_bounded_pair_loss(margin, cp.dy_target, pw,
                                                                       cfg.pcg_pair_delta, cfg.pcg_pair_over_eps,
                                                                       ploss, pg, ph);
                                                gp1 =  pg * sg1;
                                                gp2 = -pg * sg2;
                                            } else {
                                                const float margin = (sg1 * p1 - sg2 * p2) * 0.5f;
                                                const float prob_err = 1.0f / (1.0f + std::exp(std::clamp(margin, -12.0f, 12.0f)));
                                                gp1 = -0.5f * pw * sg1 * prob_err;
                                                gp2 =  0.5f * pw * sg2 * prob_err;
                                            }
                                            auto& pout = pby_st[static_cast<size_t>(st_id)];
                                            const uint8_t st8 = cp.stage;
                                            if (cp.sgn[0] != cp.sgn[1]) {
                                                pout.push_back(QatGradRec{st8, 5u, 0u, gp1 + gp2});
                                            }
                                            if (dp1 != dp2) {
                                                pout.push_back(QatGradRec{st8, 1u, static_cast<uint32_t>(dp1), gp1});
                                                pout.push_back(QatGradRec{st8, 1u, static_cast<uint32_t>(dp2), gp2});
                                            } else if (cp.sgn[0] != cp.sgn[1]) {
                                                pout.push_back(QatGradRec{st8, 1u, static_cast<uint32_t>(dp1), gp1 + gp2});
                                            }
                                            if (cp.par[0] != cp.par[1]) {
                                                pout.push_back(QatGradRec{st8, 2u, static_cast<uint32_t>(cp.par[0]), gp1});
                                                pout.push_back(QatGradRec{st8, 2u, static_cast<uint32_t>(cp.par[1]), gp2});
                                            } else if (cp.sgn[0] != cp.sgn[1]) {
                                                pout.push_back(QatGradRec{st8, 2u, static_cast<uint32_t>(cp.par[0]), gp1 + gp2});
                                            }
                                            if (cp.pot[0] != cp.pot[1]) {
                                                pout.push_back(QatGradRec{st8, 3u, static_cast<uint32_t>(cp.pot[0]), gp1});
                                                pout.push_back(QatGradRec{st8, 3u, static_cast<uint32_t>(cp.pot[1]), gp2});
                                            } else if (cp.sgn[0] != cp.sgn[1]) {
                                                pout.push_back(QatGradRec{st8, 3u, static_cast<uint32_t>(cp.pot[0]), gp1 + gp2});
                                            }
                                            if (cp.est[0] != cp.est[1]) {
                                                pout.push_back(QatGradRec{st8, 4u, static_cast<uint32_t>(cp.est[0]), gp1});
                                                pout.push_back(QatGradRec{st8, 4u, static_cast<uint32_t>(cp.est[1]), gp2});
                                            } else if (cp.sgn[0] != cp.sgn[1]) {
                                                pout.push_back(QatGradRec{st8, 4u, static_cast<uint32_t>(cp.est[0]), gp1 + gp2});
                                            }
                                            for (int p = 0; p < kNumPatterns; ++p) {
                                                const uint32_t c1 = qat_pat_canon_off[static_cast<size_t>(p)] + cp.local_canon[0][p];
                                                const uint32_t c2 = qat_pat_canon_off[static_cast<size_t>(p)] + cp.local_canon[1][p];
                                                if (c1 != c2) {
                                                    pout.push_back(QatGradRec{st8, 0u, c1, gp1});
                                                    pout.push_back(QatGradRec{st8, 0u, c2, gp2});
                                                } else if (cp.sgn[0] != cp.sgn[1]) {
                                                    pout.push_back(QatGradRec{st8, 0u, c1, gp1 + gp2});
                                                }
                                            }
                                        }
                                    } else {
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
                                                    EoFmTrainer::band_schedule(mid22_of(st_id) >> 1).wdl_tau);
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
            if (built_ds32) {
                qw->ds_table32.assign(1u, *built_ds32);
                if (built_ds_pat_ext) qw->ds_pat_ext32.assign(1u, *built_ds_pat_ext);
                if (built_ds_l2)      qw->ds_l2_head.assign(1u, *built_ds_l2);
            } else if (built_ds) {
                qw->ds_table.assign(1u, *built_ds);
            } else if (built_fm8) {
                qw->fm_table8.assign(1u, *built_fm8);
                if (built_fm_v2_8) qw->fm_v2_head8.assign(1u, *built_fm_v2_8);
            } else if (built_fm16) {
                qw->fm_table.assign(1u, *built_fm16);
                if (built_fm_v2_16) qw->fm_v2_head.assign(1u, *built_fm_v2_16);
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
                            fp_raw += static_cast<double>(eval_built_fm_q3(st_id, eff, dp, pm, po, es, mm, om)) / 1024.0;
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

        // ---------------------------------------------------------------------
        // Phase 2a: L1 Spatial-Group Nonlinear Head (8 -> 4 SCReLU -> 1)
        //           Zero-initialized W2 residual; AdamW; enabled per-stage only if Val MAE improves
        // ---------------------------------------------------------------------
        if constexpr (EvalT::kPatternVer >= 3) {
            if constexpr (kHasQuadBilinear) {
                if (cfg.train_nl_head && !has_built_nl && cfg.phase2_epochs > 0) {
                std::vector<double> q_p1_st_mae(static_cast<size_t>(n_stages), 0.0);
                (void)evaluate_quant_val_v3(false, &q_p1_st_mae);
                const bool use_compact_qb = cfg.use_pcg && !lifted_samples.empty() && lifted_hmap != nullptr;
                std::vector<std::vector<uint64_t>> tr_by_stage;
                std::array<uint32_t, kNumPatterns> qb_pat_canon_off{};
                std::vector<uint32_t> qb_canon_rep;
                std::vector<int8_t>   qb_canon_grp;
                if (use_compact_qb) {
                    const HierParentMap& hm = *lifted_hmap;
                    for (int p = 0; p < kNumPatterns; ++p) {
                        qb_pat_canon_off[static_cast<size_t>(p)] = hm.type_canon_off[tbl.pats[static_cast<size_t>(p)].type_id];
                    }
                    qb_canon_rep.assign(hm.C_c, 0u);
                    qb_canon_grp.assign(hm.C_c, -1);
                    std::vector<uint8_t> seen(hm.C_c, 0u);
                    for (int t_id = 0; t_id < kNumTypes; ++t_id) {
                        const auto& ts = tbl.types[static_cast<size_t>(t_id)];
                        const int8_t grp = static_cast<int8_t>(EvalT::v3_group_of_type(t_id));
                        for (uint32_t s = 0; s < ts.state_count; ++s) {
                            const uint32_t raw = ts.w_offset + s;
                            const uint32_t cid = hm.raw_to_canon[raw];
                            if (!seen[cid]) {
                                seen[cid] = 1u;
                                qb_canon_rep[cid] = raw;
                                qb_canon_grp[cid] = grp;
                            }
                        }
                    }
                } else {
                    tr_by_stage.resize(static_cast<size_t>(n_stages));
                    for (uint64_t idx : train_idx) {
                        const Sample32& s = at_merged(idx);
                        double td = 0.0, wt = 0.0;
                        if (!filter_and_weight_sample(idx, s, td, wt)) continue;
                        const int bk = sample_ts_bound_kind(s);
                        if (bk == 1 || bk == -1) continue;
                        const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                        tr_by_stage[static_cast<size_t>(stage_of(ply))].push_back(idx);
                    }
                }

                auto compute_qb_from_w = [](const double w_pat[kNumPatterns],
                                            uint8_t pmask, uint8_t disc_p, uint8_t disc_o,
                                            double out_f[kQuadBilinearDim]) noexcept {
                    double e_side[4];
                    for (int s = 0; s < 4; ++s) {
                        e_side[s] = w_pat[0 + s] + w_pat[4 + s] + w_pat[56 + s];
                    }
                    const double d7_main = 0.5 * (w_pat[48] + w_pat[50]);
                    const double d7_anti = 0.5 * (w_pat[49] + w_pat[51]);
                    double vc[4], ve[4], vi[4], vp[4];
                    for (int q = 0; q < 4; ++q) {
                        const int q_prev = (q + 3) & 3;
                        const double cv = w_pat[8 + q] + w_pat[12 + q] + w_pat[16 + q]
                                        + w_pat[20 + q_prev] + w_pat[24 + q];
                        vc[q] = std::clamp(cv, -16.0, 16.0);
                        ve[q] = std::clamp(0.5 * (e_side[q] + e_side[q_prev]), -16.0, 16.0);
                        vi[q] = std::clamp(w_pat[28 + q] + ((q & 1) ? d7_anti : d7_main), -16.0, 16.0);
                        vp[q] = ((pmask >> q) & 1u) ? 1.0 : -1.0;
                    }
                    const double m_ctx = static_cast<double>(static_cast<int>(disc_p) - static_cast<int>(disc_o)) * 0.0625;
                    out_f[0] = 0.25 * (vc[0] * ve[0] + vc[1] * ve[1] + vc[2] * ve[2] + vc[3] * ve[3]);
                    out_f[1] = 0.25 * (vc[0] * vi[0] + vc[1] * vi[1] + vc[2] * vi[2] + vc[3] * vi[3]);
                    out_f[2] = 0.25 * (ve[0] * vi[0] + ve[1] * vi[1] + ve[2] * vi[2] + ve[3] * vi[3]);
                    out_f[3] = 0.25 * (vc[0] * vp[0] + vc[1] * vp[1] + vc[2] * vp[2] + vc[3] * vp[3]);
                    out_f[4] = 0.25 * (ve[0] * vp[0] + ve[1] * vp[1] + ve[2] * vp[2] + ve[3] * vp[3]);
                    out_f[5] = 0.25 * (vc[0] * vc[1] + vc[1] * vc[2] + vc[2] * vc[3] + vc[3] * vc[0]);
                    out_f[6] = 0.50 * (vc[0] * vc[2] + vc[1] * vc[3]);
                    out_f[7] = 0.25 * (vc[0] + vc[1] + vc[2] + vc[3]) * m_ctx;
                };

                trainer_pool->run([&](int tid) {
                    std::vector<float> fq_w;
                    for (int st_id = tid; st_id < n_stages; st_id += n_threads) {
                        auto& st = stages[static_cast<size_t>(st_id)];
                        for (int j = 0; j < kQuadBilinearDim; ++j) st.qb_w[j] = 0.0f;
                        st.qb_enabled = false;

                        const size_t n_st_s = use_compact_qb
                            ? (lifted_stage_off[static_cast<size_t>(st_id + 1)] - lifted_stage_off[static_cast<size_t>(st_id)])
                            : tr_by_stage[static_cast<size_t>(st_id)].size();
                        if (n_st_s < 16u) continue;

                        // Use finalized, symmetrized, bias-corrected quantized linear weights from qw->stages[st_id]
                        const auto& qtab = qw->stages[static_cast<size_t>(st_id)];
                        const float fq_bias = static_cast<float>(qtab.linear_bias) / 1024.0f;
                        std::array<float, kSurplusStates>  fq_surp{};
                        std::array<float, kParityStates>   fq_par{};
                        std::array<float, kPotMobStates>   fq_pot{};
                        std::array<float, kEdgeStabStates> fq_est{};
                        for (int i = 0; i < kSurplusStates; ++i)  fq_surp[static_cast<size_t>(i)] = static_cast<float>(qtab.surplus[static_cast<size_t>(i)]) / 1024.0f;
                        for (int i = 0; i < kParityStates; ++i)   fq_par[static_cast<size_t>(i)]  = static_cast<float>(qtab.parity_lut[static_cast<size_t>(i)]) / 1024.0f;
                        for (int i = 0; i < kPotMobStates; ++i)   fq_pot[static_cast<size_t>(i)]  = static_cast<float>(qtab.potmob_diff[static_cast<size_t>(i)]) / 1024.0f;
                        for (int i = 0; i < kEdgeStabStates; ++i) fq_est[static_cast<size_t>(i)]  = static_cast<float>(qtab.edge_stab_diff[static_cast<size_t>(i)]) / 1024.0f;

                        constexpr int D = kQuadBilinearDim;
                        struct QbRow {
                            float r;
                            float wt;
                            float f[D];
                        };
                        std::vector<QbRow> qb_rows;
                        qb_rows.reserve(n_st_s);

                        if (use_compact_qb) {
                            const uint32_t C_c = lifted_hmap->C_c;
                            fq_w.resize(C_c);
                            for (int t_id = 0; t_id < kNumTypes; ++t_id) {
                                const auto& ts = tbl.types[static_cast<size_t>(t_id)];
                                const uint32_t sc = ts.state_count;
                                if (EvalT::v3_is_i16_type(t_id)) {
                                    const int16_t* wp = qtab.w_i16 + EvalT::kV3I16Off[static_cast<size_t>(t_id)];
                                    for (uint32_t s = 0; s < sc; ++s) {
                                        fq_w[lifted_hmap->raw_to_canon[ts.w_offset + s]] = static_cast<float>(wp[s]) / 1024.0f;
                                    }
                                } else {
                                    const uint8_t sh = EvalT::v3_stage_shift_for_type(qtab, t_id);
                                    const float scale = static_cast<float>(EvalT::v3_scale_from_shift(sh));
                                    const int8_t* wp = qtab.w_i8 + EvalT::kV3I8Off[static_cast<size_t>(t_id)];
                                    for (uint32_t s = 0; s < sc; ++s) {
                                        fq_w[lifted_hmap->raw_to_canon[ts.w_offset + s]] = static_cast<float>(wp[s]) / scale;
                                    }
                                }
                            }
                            const size_t s_beg = lifted_stage_off[static_cast<size_t>(st_id)];
                            const size_t s_end = lifted_stage_off[static_cast<size_t>(st_id + 1)];
                            for (size_t idx_s = s_beg; idx_s < s_end; ++idx_s) {
                                const auto& cs = lifted_samples[idx_s];
                                double w_pat[kNumPatterns];
                                double lin = static_cast<double>(fq_bias
                                           + fq_surp[static_cast<size_t>(cs.disc_p)]
                                           + fq_par[static_cast<size_t>(cs.parity_idx)]
                                           + fq_pot[static_cast<size_t>(cs.potmob_idx)]
                                           + fq_est[static_cast<size_t>(cs.estab_idx)]);
                                for (int p = 0; p < kNumPatterns; ++p) {
                                    const double wp = static_cast<double>(fq_w[qb_pat_canon_off[static_cast<size_t>(p)] + cs.local_canon[p]]);
                                    w_pat[p] = wp;
                                    lin += wp;
                                }
                                double f[D];
                                compute_qb_from_w(w_pat, cs.pad[1], cs.disc_p, cs.pad[0], f);
                                QbRow row{};
                                row.r  = static_cast<float>(static_cast<double>(cs.target) - lin);
                                row.wt = cs.base_weight;
                                for (int d = 0; d < D; ++d) row.f[d] = static_cast<float>(f[d]);
                                qb_rows.push_back(row);
                            }
                        } else {
                            fq_w.resize(static_cast<size_t>(kTotalStates));
                            for (int t_id = 0; t_id < kNumTypes; ++t_id) {
                                const auto& ts = tbl.types[static_cast<size_t>(t_id)];
                                const uint32_t sc = ts.state_count;
                                if (EvalT::v3_is_i16_type(t_id)) {
                                    const int16_t* wp = qtab.w_i16 + EvalT::kV3I16Off[static_cast<size_t>(t_id)];
                                    for (uint32_t s = 0; s < sc; ++s) {
                                        fq_w[ts.w_offset + s] = static_cast<float>(wp[s]) / 1024.0f;
                                    }
                                } else {
                                    const uint8_t sh = EvalT::v3_stage_shift_for_type(qtab, t_id);
                                    const float scale = static_cast<float>(EvalT::v3_scale_from_shift(sh));
                                    const int8_t* wp = qtab.w_i8 + EvalT::kV3I8Off[static_cast<size_t>(t_id)];
                                    for (uint32_t s = 0; s < sc; ++s) {
                                        fq_w[ts.w_offset + s] = static_cast<float>(wp[s]) / scale;
                                    }
                                }
                            }
                            const auto& st_samples = tr_by_stage[static_cast<size_t>(st_id)];
                            for (uint64_t gidx : st_samples) {
                                const Sample32& s = at_merged(gidx);
                                double target_d = 0.0, wt = 0.0;
                                if (!filter_and_weight_sample(gidx, s, target_d, wt)) continue;
                                const int bk = sample_ts_bound_kind(s);
                                if (bk == 1 || bk == -1) continue;
                                const uint8_t dp = static_cast<uint8_t>(bb::popcount(s.P));
                                const uint8_t do_c = static_cast<uint8_t>(bb::popcount(s.O));
                                const uint8_t pm = EvalT::quad_parity_mask(s.P, s.O);
                                const uint8_t po = EvalT::potmob_diff_idx(s.P, s.O);
                                const uint8_t es = EvalT::edge_stab_diff_idx(s.P, s.O);
                                uint16_t eff[kNumPatterns];
                                EvalT::extract_indices(s.P, s.O, eff);
                                double w_pat[kNumPatterns];
                                double lin = static_cast<double>(fq_bias
                                           + fq_surp[static_cast<size_t>(dp)]
                                           + fq_par[static_cast<size_t>(pm)]
                                           + fq_pot[static_cast<size_t>(po)]
                                           + fq_est[static_cast<size_t>(es)]);
                                for (int p = 0; p < kNumPatterns; ++p) {
                                    const double wp = static_cast<double>(fq_w[tbl.w_off[static_cast<size_t>(p)] + eff[p]]);
                                    w_pat[p] = wp;
                                    lin += wp;
                                }
                                double f[D];
                                compute_qb_from_w(w_pat, pm, dp, do_c, f);
                                QbRow row{};
                                row.r  = static_cast<float>(target_d - lin);
                                row.wt = static_cast<float>(wt);
                                for (int d = 0; d < D; ++d) row.f[d] = static_cast<float>(f[d]);
                                qb_rows.push_back(row);
                            }
                        }
                        if (qb_rows.size() < 16u) continue;

                        double w_cur[D]{};
                        for (int irls = 0; irls < 3; ++irls) {
                            double A[D][D]{};
                            double b[D]{};
                            for (int d = 0; d < D; ++d) A[d][d] = 50.0; // L2 ridge prior

                            for (const auto& row : qb_rows) {
                                const double r = static_cast<double>(row.r);
                                double pred_qb = 0.0;
                                for (int d = 0; d < D; ++d) pred_qb += w_cur[d] * static_cast<double>(row.f[d]);
                                double w_eff = static_cast<double>(row.wt);
                                if (irls > 0) {
                                    const double e = std::abs(r - pred_qb);
                                    const double huber_d = 3.0;
                                    if (e > huber_d) w_eff *= (huber_d / e);
                                }
                                for (int i = 0; i < D; ++i) {
                                    const double wfi = w_eff * static_cast<double>(row.f[i]);
                                    b[i] += wfi * r;
                                    for (int j = i; j < D; ++j) A[i][j] += wfi * static_cast<double>(row.f[j]);
                                }
                            }
                            for (int i = 0; i < D; ++i) {
                                for (int j = 0; j < i; ++j) A[i][j] = A[j][i];
                            }
                            // Solve 8x8 SPD system via Gaussian elimination with partial pivoting
                            double M[D][D + 1];
                            for (int i = 0; i < D; ++i) {
                                for (int j = 0; j < D; ++j) M[i][j] = A[i][j];
                                M[i][D] = b[i];
                            }
                            bool ok = true;
                            for (int col = 0; col < D; ++col) {
                                int piv = col;
                                for (int row = col + 1; row < D; ++row) {
                                    if (std::abs(M[row][col]) > std::abs(M[piv][col])) piv = row;
                                }
                                if (std::abs(M[piv][col]) < 1.0e-12) { ok = false; break; }
                                if (piv != col) {
                                    for (int j = col; j <= D; ++j) std::swap(M[col][j], M[piv][j]);
                                }
                                const double inv_p = 1.0 / M[col][col];
                                for (int row = col + 1; row < D; ++row) {
                                    const double fac = M[row][col] * inv_p;
                                    for (int j = col; j <= D; ++j) M[row][j] -= fac * M[col][j];
                                }
                            }
                            if (!ok) break;
                            for (int i = D - 1; i >= 0; --i) {
                                double sum = M[i][D];
                                for (int j = i + 1; j < D; ++j) sum -= M[i][j] * w_cur[j];
                                w_cur[i] = std::clamp(sum / M[i][i], -2.0, 2.0);
                            }
                        }
                        for (int j = 0; j < D; ++j) {
                            const float qbw = static_cast<float>(w_cur[j]);
                            st.qb_w[j] = qbw;
                            qw->stages[static_cast<size_t>(st_id)].qb_w[j] = qbw;
                        }
                        st.qb_enabled = true;
                        qw->stages[static_cast<size_t>(st_id)].qb_enabled = 1u;
                    }
                });

                std::vector<double> q_p2_st_mae(static_cast<size_t>(n_stages), 0.0);
                (void)evaluate_quant_val_v3(true, &q_p2_st_mae);
                int enabled_cnt = 0;
                for (int st = 0; st < n_stages; ++st) {
                    if (q_p2_st_mae[static_cast<size_t>(st)] + 0.002 < q_p1_st_mae[static_cast<size_t>(st)]) {
                        stages[static_cast<size_t>(st)].qb_enabled = true;
                        qw->stages[static_cast<size_t>(st)].qb_enabled = 1u;
                        ++enabled_cnt;
                    } else {
                        stages[static_cast<size_t>(st)].qb_enabled = false;
                        qw->stages[static_cast<size_t>(st)].qb_enabled = 0u;
                        for (int j = 0; j < kQuadBilinearDim; ++j) {
                            stages[static_cast<size_t>(st)].qb_w[j] = 0.0f;
                            qw->stages[static_cast<size_t>(st)].qb_w[j] = 0.0f;
                        }
                    }
                }
                rep.nl_stages_enabled = enabled_cnt;
                rep.phase2_val = evaluate_quant_val_v3(true);
                } else if (!has_built_nl) {
                    rep.phase2_val = rep.phase1_val;
                }
            } else if (!has_built_nl) {
                rep.phase2_val = rep.phase1_val;
            }
        } else if (cfg.train_nl_head && cfg.phase2_epochs > 0) {
            std::normal_distribution<float> nd(0.0f, 0.25f);
            for (int st = 0; st < n_stages; ++st) {
                stages[static_cast<size_t>(st)].nl_enabled = true;
                for (int j = 0; j < kNlHidden; ++j) {
                    stages[static_cast<size_t>(st)].nl_b1[j] = 0.0f;
                    stages[static_cast<size_t>(st)].nl_w2[j] = 0.0f;
                    for (int k = 0; k < kNumGroups; ++k) stages[static_cast<size_t>(st)].nl_w1[j][k] = nd(rng_);
                }
            }

            const size_t p2_total = static_cast<size_t>(cfg.phase2_epochs) * batches_per_ep;
            size_t p2_b = 0;
            for (int ep = 0; ep < cfg.phase2_epochs; ++ep) {
                build_epoch_order(order);
                for (size_t b0 = 0; b0 < order.size(); b0 += step_sz) {
                    const size_t b1 = std::min(order.size(), b0 + step_sz);
                    const size_t bn = b1 - b0;
                    const double prog = static_cast<double>(p2_b) / static_cast<double>(std::max<size_t>(1, p2_total - 1));
                    const float lr = cfg.p2_lr_end + (cfg.p2_lr_start - cfg.p2_lr_end) *
                                     static_cast<float>(0.5 * (1.0 + std::cos(3.14159265358979323846 * prog)));
                    ++p2_b;

                    struct NlGrad {
                        float w1[kNlHidden][kNumGroups]{};
                        float b1[kNlHidden]{};
                        float w2[kNlHidden]{};
                        uint32_t cnt = 0;
                    };
                    std::vector<std::vector<NlGrad>> t_nl(static_cast<size_t>(n_threads), std::vector<NlGrad>(static_cast<size_t>(n_stages)));

                    auto worker = [&](int tid) {
                        const size_t s0 = b0 + (bn * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                        const size_t s1 = b0 + (bn * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                        auto& ng = t_nl[static_cast<size_t>(tid)];
                        for (size_t i = s0; i < s1; ++i) {
                            const uint64_t gidx = order[i];
                            const Sample32& s = at_merged(gidx);
                            double target_d = 0.0, wt_d = 0.0;
                            if (!filter_and_weight_sample(gidx, s, target_d, wt_d)) continue;
                            const int bk = sample_ts_bound_kind(s);
                            if (bk == 1 || bk == -1) continue;
                            const float wt = static_cast<float>(wt_d);
                            const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                            const int st_id = stage_of(ply);
                            uint16_t eff[kNumPatterns];
                            EvalT::extract_indices(s.P, s.O, eff);
                            float g[kNumGroups], a[kNlHidden], sv[kNlHidden];
                            const float lin = forward_hpf_linear(st_id, eff, g, bb::popcount(s.P));
                            const float nl  = forward_nl(stages[static_cast<size_t>(st_id)], g, a, sv);
                            const float dL_dy = wt * loss_grad_scalar(st_id, lin + nl, static_cast<float>(target_d));

                            float x[kNumGroups];
                            for (int k = 0; k < kNumGroups; ++k) x[k] = std::clamp(g[k], -31.875f, 31.875f);

                            auto& stg = ng[static_cast<size_t>(st_id)];
                            const auto& st = stages[static_cast<size_t>(st_id)];
                            stg.cnt++;
                            for (int j = 0; j < kNlHidden; ++j) {
                                stg.w2[j] += dL_dy * sv[j];
                                if (a[j] > 0.0f && a[j] < 15.875f) {
                                    const float dL_dz = dL_dy * st.nl_w2[j] * a[j];
                                    stg.b1[j] += dL_dz;
                                    for (int k = 0; k < kNumGroups; ++k) stg.w1[j][k] += dL_dz * x[k];
                                }
                            }
                        }
                    };

                    trainer_pool->run(worker);

                    for (int st_id = 0; st_id < n_stages; ++st_id) {
                        uint32_t tot_c = 0u;
                        for (int t = 0; t < n_threads; ++t) tot_c += t_nl[static_cast<size_t>(t)][static_cast<size_t>(st_id)].cnt;
                        if (tot_c == 0u) continue;
                        const float inv_c = 1.0f / static_cast<float>(tot_c);
                        auto& st = stages[static_cast<size_t>(st_id)];
                        ++st.nl_step;
                        const float bc1 = 1.0f - std::pow(kBeta1, static_cast<float>(std::min<uint32_t>(st.nl_step, 1000u)));
                        const float bc2 = 1.0f - std::pow(kBeta2, static_cast<float>(std::min<uint32_t>(st.nl_step, 10000u)));
                        auto upd = [&](float& p, float& m, float& v, float g_avg, float wd, float lim) {
                            m = kBeta1 * m + (1.0f - kBeta1) * g_avg;
                            v = kBeta2 * v + (1.0f - kBeta2) * g_avg * g_avg;
                            p = std::clamp(p * (1.0f - lr * wd) - lr * (m / bc1) / (std::sqrt(v / bc2) + kEps), -lim, lim);
                        };
                        for (int j = 0; j < kNlHidden; ++j) {
                            float gw2 = 0.0f, gb1 = 0.0f;
                            for (int t = 0; t < n_threads; ++t) {
                                gw2 += t_nl[static_cast<size_t>(t)][static_cast<size_t>(st_id)].w2[j];
                                gb1 += t_nl[static_cast<size_t>(t)][static_cast<size_t>(st_id)].b1[j];
                            }
                            upd(st.nl_w2[j], st.nl_w2_m[j], st.nl_w2_v[j], gw2 * inv_c, 5.0e-3f, 0.50f);
                            upd(st.nl_b1[j], st.nl_b1_m[j], st.nl_b1_v[j], gb1 * inv_c, 0.0f,   16.0f);
                            for (int k = 0; k < kNumGroups; ++k) {
                                float gw1 = 0.0f;
                                for (int t = 0; t < n_threads; ++t) gw1 += t_nl[static_cast<size_t>(t)][static_cast<size_t>(st_id)].w1[j][k];
                                upd(st.nl_w1[j][k], st.nl_w1_m[j][k], st.nl_w1_v[j][k], gw1 * inv_c, 1.0e-3f, 4.0f);
                            }
                        }
                    }
                }
            }

            std::vector<double> p2_st_mae(static_cast<size_t>(n_stages), 0.0);
            (void)evaluate_val(true, &p2_st_mae);
            int enabled_cnt = 0;
            for (int st = 0; st < n_stages; ++st) {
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

        // Release lifted PCG buffers now that Phase 1.5 QAT and Phase 2a are complete
        lifted_hmap.reset();
        std::vector<CompactSample>().swap(lifted_samples);
        std::vector<size_t>().swap(lifted_stage_off);
        std::vector<CompactPair>().swap(lifted_pairs);
        std::vector<uint32_t>().swap(lifted_child_obs_cnt);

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
        if (cfg.train_sigma && cfg.sigma_epochs > 0) {
            std::vector<double> stage_s_sq(static_cast<size_t>(n_stages), 0.0);
            std::vector<uint64_t> stage_ev_n(static_cast<size_t>(n_stages), 0u);
            trainer_pool->run([&](int tid) {
                std::unique_ptr<EvalT> qeval_sig;
                if constexpr (EvalT::kPatternVer >= 3) {
                    qeval_sig = std::make_unique<EvalT>(qw, cfg.train_nl_head || has_built_nl, false);
                }
                for (int st_id = tid; st_id < n_stages; st_id += n_threads) {
                    auto& st_samples = val_by_stage[static_cast<size_t>(st_id)];
                    if (st_samples.empty()) continue;
                    auto& st = stages[static_cast<size_t>(st_id)];
                    std::vector<float> st_abs_err(st_samples.size());
                    for (size_t j = 0; j < st_samples.size(); ++j) {
                        const uint32_t vk = st_samples[j];
                        const auto& vc = val_cache[vk];
                        if constexpr (EvalT::kPatternVer >= 3) {
                            const Sample32& s = at_merged(val_idx[vk]);
                            const double pred = static_cast<double>(qeval_sig->evaluate_stateless(s.P, s.O, static_cast<int>(vc.ply)).score)
                                              / static_cast<double>(SCORE_UNIT);
                            st_abs_err[j] = static_cast<float>(std::abs(pred - vc.target));
                        } else {
                            float g[kNumGroups];
                            float pred = forward_hpf_linear(st_id, vc.eff, g, vc.dp, vc.pmask, vc.pot_i, vc.stab_i);
                            if (st.nl_enabled) {
                                float a[kNlHidden], sv[kNlHidden];
                                pred += forward_nl(st, g, a, sv);
                            }
                            st_abs_err[j] = static_cast<float>(std::abs(static_cast<double>(pred) - vc.target));
                        }
                    }
                    const bool use_oof_split = (val_idx.size() >= 100u && st_samples.size() >= 5u);
                    std::vector<uint32_t> tr_perm, ev_list;
                    tr_perm.reserve(st_samples.size());
                    ev_list.reserve(st_samples.size());
                    for (size_t j = 0; j < st_samples.size(); ++j) {
                        if (use_oof_split) {
                            if ((j % 5u) == 0u) ev_list.push_back(static_cast<uint32_t>(j));
                            else                tr_perm.push_back(static_cast<uint32_t>(j));
                        } else {
                            tr_perm.push_back(static_cast<uint32_t>(j));
                            ev_list.push_back(static_cast<uint32_t>(j));
                        }
                    }
                    for (int ep = 0; ep < cfg.sigma_epochs; ++ep) {
                        std::mt19937_64 st_rng(
                            cfg.seed ^ (0x51A00000ULL + static_cast<uint64_t>(st_id) * 0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(ep)));
                        std::shuffle(tr_perm.begin(), tr_perm.end(), st_rng);
                        for (uint32_t pj : tr_perm) {
                            const auto& vc = val_cache[st_samples[pj]];
                            const float err = st_abs_err[pj];
                            const float target_var = std::min(err * err, 36.0f);

                            float pred_var = 0.0f;
                            for (int i = 0; i < kVarInsts; ++i) {
                                const uint8_t p = tbl.var_pat_idx[static_cast<size_t>(i)];
                                const uint32_t vo = var_raw_to_canon[tbl.var_off[static_cast<size_t>(i)] + vc.eff[p]];
                                pred_var += st.var[vo];
                                if (ep == 0) var_cnt[static_cast<size_t>(st_id)][vo] += 1u;
                            }
                            const float grad = (pred_var - target_var) / static_cast<float>(kVarInsts);
                            for (int i = 0; i < kVarInsts; ++i) {
                                const uint8_t p = tbl.var_pat_idx[static_cast<size_t>(i)];
                                const uint32_t vo = var_raw_to_canon[tbl.var_off[static_cast<size_t>(i)] + vc.eff[p]];
                                st.var_g2[vo] += grad * grad;
                                st.var[vo] = std::clamp(
                                    st.var[vo] - cfg.sigma_lr * grad / std::sqrt(st.var_g2[vo]),
                                    0.0f, 3.98f
                                );
                            }
                        }
                    }
                    double local_sq = 0.0;
                    for (uint32_t pj : ev_list) {
                        const auto& vc = val_cache[st_samples[pj]];
                        float pv = 0.0f;
                        for (int i = 0; i < kVarInsts; ++i) {
                            const uint8_t p = tbl.var_pat_idx[static_cast<size_t>(i)];
                            pv += st.var[var_raw_to_canon[tbl.var_off[static_cast<size_t>(i)] + vc.eff[p]]];
                        }
                        const double diff_sig = std::sqrt(std::max(0.0, static_cast<double>(pv))) - static_cast<double>(st_abs_err[pj]);
                        local_sq += diff_sig * diff_sig;
                    }
                    stage_s_sq[static_cast<size_t>(st_id)] = local_sq;
                    stage_ev_n[static_cast<size_t>(st_id)] = static_cast<uint64_t>(ev_list.size());
                }
            });
            double s_sq = 0.0;
            uint64_t ev_tot = 0u;
            for (int st_id = 0; st_id < n_stages; ++st_id) {
                s_sq   += stage_s_sq[static_cast<size_t>(st_id)];
                ev_tot += stage_ev_n[static_cast<size_t>(st_id)];
            }
            rep.sigma_rmse_discs = (ev_tot == 0u) ? 0.0 : std::sqrt(s_sq / static_cast<double>(ev_tot));
        }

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
            const bool do_sigma = (cfg.train_sigma && cfg.sigma_epochs > 0);
            uint8_t* dst_var = qw->var_ptr(st_id);
            if (do_sigma) {
                double sum_wv = 0.0;
                uint64_t sum_c = 0;
                for (int i = 0; i < kVarStates; ++i) {
                    if (var_raw_to_canon[static_cast<size_t>(i)] != static_cast<uint32_t>(i)) continue;
                    const uint32_t vc = var_cnt[static_cast<size_t>(st_id)][static_cast<size_t>(i)];
                    if (vc > 0u) {
                        sum_wv += static_cast<double>(vc) * static_cast<double>(src.var[static_cast<size_t>(i)]);
                        sum_c  += vc;
                    }
                }
                const double v_stage = (sum_c > 0) ? (sum_wv / static_cast<double>(sum_c)) : (16.0 / 32.0);
                for (int i = 0; i < kVarStates; ++i) {
                    if (var_raw_to_canon[static_cast<size_t>(i)] != static_cast<uint32_t>(i)) continue;
                    const uint32_t vc = var_cnt[static_cast<size_t>(st_id)][static_cast<size_t>(i)];
                    const double n = static_cast<double>(vc);
                    const double v_eb  = (n * static_cast<double>(src.var[static_cast<size_t>(i)]) + 16.0 * v_stage) / (n + 16.0);
                    const double v_exp = v_eb * (1.0 + 0.35 * (8.0 / (n + 8.0)));
                    const long vq = std::lround(v_exp * EvalT::kVarScaleQ6);
                    dst_var[i] = static_cast<uint8_t>(std::clamp<long>(vq, 1L, 255L));
                }
                for (int i = 0; i < kVarStates; ++i) {
                    const uint32_t c = var_raw_to_canon[static_cast<size_t>(i)];
                    dst_var[i] = dst_var[c];
                    if (var_cnt[static_cast<size_t>(st_id)][c] == 0u) ++var_unseen_cnt;
                    if (dst_var[i] == 0u) ++var_zero_cnt;
                }
            } else {
                std::memset(dst_var, 0, static_cast<size_t>(kVarStates));
                var_unseen_cnt += static_cast<uint64_t>(kVarStates);
                var_zero_cnt   += static_cast<uint64_t>(kVarStates);
            }
        }
        if constexpr (EvalT::kPatternVer < 3) {
            qw->symmetrize();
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
                    fp += static_cast<float>(eval_built_fm_q3(st_id, vc.eff, vc.dp, vc.pmask, vc.pot_i, vc.stab_i, vc.my_mob, vc.opp_mob)) / 1024.0f;
                } else if constexpr (kHasQuadBilinear) {
                    if (stages[static_cast<size_t>(st_id)].qb_enabled) {
                        fp += forward_qb_fp32(stages[static_cast<size_t>(st_id)], vc.eff, vc.pmask, vc.dp, vc.do_c);
                    }
                }
            } else if (stages[static_cast<size_t>(st_id)].nl_enabled) {
                float a[kNlHidden], sv[kNlHidden];
                fp += forward_nl(stages[static_cast<size_t>(st_id)], g, a, sv);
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

private:
    static inline uint64_t splitmix64(uint64_t x) noexcept {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    std::mt19937_64 rng_;
};

using P2CoreTrainer   = P2CoreTrainerT<p2c::eval::P2CoreEval>;
using P2CoreV2Trainer = P2CoreTrainerT<p2c::eval::P2CoreV2Eval>;
using P2CoreV3Trainer = P2CoreTrainerT<p2c::eval::P2CoreV3Eval>;
using P2CoreV4Trainer = P2CoreTrainerT<p2c::eval::P2CoreV4Eval>;

} // namespace p2c::train
