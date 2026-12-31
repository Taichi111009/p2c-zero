// Responsibility: P2Core training configuration, report structs, HL-Gauss/FM/Dual-SCReLU
// loss helpers, D4-equivariant ownership auxiliary head, and 1-ply eval-jitter audit.
#pragma once

#include "core/bitboard_simd.hpp"
#include "eval/eval_p2core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace p2c::train {

namespace detail {

struct BandSchedule {
    double w_ply;
    double huber_delta;
    double wdl_tau;
    double wdl_ratio;
    double hub_ratio;
};

static constexpr BandSchedule band_schedule(int band) noexcept {
    constexpr double kW[11]   = {0.90, 1.05, 1.25, 1.45, 1.60, 1.70, 1.75, 1.75, 1.50, 1.25, 0.90};
    constexpr double kDel[11] = {8.0,  7.5,  7.0,  6.5,  6.0,  5.5,  5.0,  4.5,  4.0,  3.5,  3.0};
    constexpr double kTau[11] = {7.5,  7.0,  6.5,  6.0,  5.5,  4.8,  4.2,  3.8,  3.4,  3.0,  2.8};
    constexpr double kWdl[11] = {0.25, 0.25, 0.25, 0.25, 0.25, 0.20, 0.20, 0.20, 0.15, 0.10, 0.10};
    const int b = (band < 0) ? 0 : ((band > 10) ? 10 : band);
    return BandSchedule{kW[b], kDel[b], kTau[b], kWdl[b], 1.0 - kWdl[b]};
}

static constexpr int coarse_of(int st) noexcept {
    if (st <= 1)  return 0;
    if (st <= 3)  return 1;
    if (st <= 7)  return 2;
    if (st <= 13) return 3;
    if (st <= 19) return 4;
    return 5;
}

} // namespace detail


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
    float    mlp_kappa            = -1.0f;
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
    float    ds_lin_mob_max        = 31.5f;   // E53-B: Clamp for DS linear mobility head (0.0 = hidden-only, FastGate-safe)
    bool     ds_pairwise           = false;   // E53-C: Signed Pairwise[kRank/2] bilinear interaction (0 L2 cost)
    int      ds_rank               = 16;      // Phase E41: Dual-SCReLU hidden rank (16 or 32; default 16 = 0-bit compat)
    bool     ds_l2                 = false;   // Phase E42: Enable L2(16, SCReLU) + Skip head (requires ds_rank == 32)
    bool     ds_pat8               = false;   // Phase E42: Enable 8-type Dual-SCReLU (+T8,T9,T13; requires V3 & ds_rank == 32)
    bool     ds_p10                = false;   // Phase E55-A: Enable 1-Bank D4-canonical 10-pattern DS32-P10 (requires V3 & ds_rank == 32)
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


} // namespace p2c::train
