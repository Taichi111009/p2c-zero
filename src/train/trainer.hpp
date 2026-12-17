#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/thread_pool.hpp"
#include "core/types.hpp"
#include "eval/eval_common.hpp"
#include "eval/eval_l2_hybrid.hpp"
#include "eval/eval_ntuple.hpp"
#include "train/ring_buffer.hpp"

namespace p2c::train {

enum class LossMode {
    Huber      = 0,
    CalRankWdl = 1
};

struct TrainConfig {
    int      batch_size             = 1024;
    int      num_threads            = 4;
    float    lr                     = 1.0f;
    float    beta1                  = 0.9f;
    float    beta2                  = 0.999f;
    float    eps                    = 1e-8f;
    float    weight_decay           = 1e-4f;
    float    wd_glob                = 1e-5f;  // P2-HPF global-parity weight decay
    float    wd_stage               = 4e-5f;  // P2-HPF 16-stage weight decay
    float    wd_fine                = 2e-4f;  // P2-HPF fine residual weight decay
    float    lambda                 = 0.5f;   // target = (1-lambda)*final_diff + lambda*(search_score/128)
    float    huber_delta            = 4.0f;   // Huber delta in discs
    float    bellman_weight         = 0.0f;   // Bellman consistency weight (when next sample available)
    float    sigma_loss_weight      = 0.25f;  // Stop-Gradient beta-NLL weight
    float    sigma_trunk_grad_scale = 0.0f;   // 0.0 = strictly isolate value trunk from sigma head
    float    ply_smooth_lambda      = 0.0f;   // Same-parity adjacent ply smoothing (Cand A)
    float    treestrap_weight       = 0.25f;  // TreeStrap internal-node boundary Huber loss weight
    LossMode loss_mode              = LossMode::Huber;
    float    wdl_weight             = 0.50f;  // CalRank-WDL logistic KL weight
    float    huber_cal_weight       = 0.20f;  // CalRank-WDL close-game Huber calibration weight
    float    wdl_tau                = 8.0f;   // CalRank-WDL temperature in discs
    bool     use_sigma_weight       = false;  // Stop-Gradient uncertainty sample weighting
    float    count_damp_n0          = 0.0f;   // Scale-invariant count damping (>0 enables min(1, sqrt(tc/n0)))
    float    ema_decay              = 0.0f;   // Lazy Exact EMA decay (>0 enables EMA tracking)
    float    leaf_research_weight   = 0.75f;  // Phase B Sample32 S32_IS_LEAF_RESEARCH loss weight
    bool     pair_rank_enabled      = false;  // Phase C L_pair PV-leaf pairwise ranking loss
    float    pair_loss_weight       = 1.0f;   // L_pair overall weight
    float    pair_huber_coeff       = 0.35f;  // L_pair difference Huber coefficient
    float    pair_rank_coeff        = 0.25f;  // L_pair softplus margin ranking coefficient
    float    pair_margin_kappa      = 0.50f;  // L_pair margin scale kappa
    float    pair_rank_tau          = 2.0f;   // L_pair ranking temperature tau_r (discs)
    float    pair_min_diff          = 0.5f;   // L_pair min root disc gap (discs)
    float    pair_max_diff          = 8.0f;   // L_pair max root disc gap (discs)
    bool     learn_rank_alpha       = false;  // E1-1: learnable temperature alpha_rank[16] on Soft-WDL & L_rank
    float    cal_huber_delta        = 8.0f;   // E1-1: calibration Huber delta when learn_rank_alpha=true
    float    slope_reg_lambda       = 0.0f;   // E1-1: batch covariance slope regularization (>0 enables)
    float    slope_reg_eps          = 1.0f;   // E1-1: denominator epsilon for covariance slope
    float    wd_sub                 = 2e-5f;  // E1-2: spatial sub-tuple weight decay
    float    eb_kf                  = 0.0f;   // E1-2: Empirical Bayes fine shrinkage constant k_f
    float    eb_ks                  = 0.0f;   // E1-2: Empirical Bayes stage shrinkage constant k_s
    float    fast_loss_weight       = 0.0f;   // E1-3A: fused 24-pattern linear auxiliary Huber loss weight
    bool     qat_enabled            = false;  // STE rounding to quantized INT8/INT16 levels
};

struct TrainBatchItem {
    TrainingSample sample{};
    bool           has_next = false;
    TrainingSample next_sample{};
};

struct TrainBatchItemV2 {
    Sample32 sample{};
};

struct BatchMetrics {
    double   total_loss      = 0.0;
    double   value_loss      = 0.0;
    double   sigma_loss      = 0.0;
    double   fast_loss       = 0.0;
    double   bellman_loss    = 0.0;
    double   pair_loss       = 0.0;
    double   pair_rank_acc   = 0.0;
    double   slope_loss      = 0.0;
    double   batch_slope     = 1.0;
    double   rmse_discs      = 0.0;
    double   mae_discs       = 0.0;
    double   root_rmse_discs = 0.0;
    double   leaf_rmse_discs = 0.0;
    double   ts_viol_rate    = 0.0;
    uint64_t root_count      = 0;
    uint64_t leaf_count      = 0;
    uint64_t pair_count      = 0;
    uint64_t ts_count        = 0;
    uint64_t ts_viol_count   = 0;
};

namespace detail {

inline float qat_round_clamp(float v, float lo, float hi, bool qat) noexcept {
    const float c = std::clamp(v, lo, hi);
    return qat ? std::round(c) : c;
}

inline double qat_shift_clamp(double v, double lo, double hi, bool qat) noexcept {
    const double q = qat ? std::floor(v) : v;
    return std::clamp(q, lo, hi);
}

inline double qat_floor_only(double v, bool qat) noexcept {
    return qat ? std::floor(v) : v;
}

inline float compute_target_discs(const TrainingSample& s, float lambda) noexcept {
    if ((s.flags & FLAG_ENDGAME_EXACT) != 0u) {
        return static_cast<float>(s.final_diff);
    }
    const float search_d = static_cast<float>(s.search_score) / static_cast<float>(SCORE_UNIT);
    if ((s.flags & FLAG_OFFPOLICY_TRUNCATE) != 0u) {
        return search_d;
    }
    const float final_d = static_cast<float>(s.final_diff);
    return (1.0f - lambda) * final_d + lambda * search_d;
}

inline double huber_loss_and_grad(double pred, double target, double delta, double& d_pred) noexcept {
    const double err = pred - target;
    const double abs_e = std::abs(err);
    if (abs_e <= delta) {
        d_pred = err;
        return 0.5 * err * err;
    }
    d_pred = (err > 0.0) ? delta : -delta;
    return delta * (abs_e - 0.5 * delta);
}

struct SampleLossSpec {
    double l_val       = 0.0;
    double d_pred      = 0.0;
    double d_theta     = 0.0;
    double target      = 0.0;
    double err         = 0.0;
    bool   use_sigma   = true;
    bool   use_bellman = true;
};

inline double stable_sigmoid(double x) noexcept {
    if (x >= 0.0) {
        const double z = std::exp(-x);
        return 1.0 / (1.0 + z);
    }
    const double z = std::exp(x);
    return z / (1.0 + z);
}

inline double stable_softplus(double x) noexcept {
    if (x >= 0.0) {
        return x + std::log1p(std::exp(-x));
    }
    return std::log1p(std::exp(x));
}

inline void eval_base_value_loss_and_grad(double y, double pred_discs, double u_sigma,
                                          const TrainConfig& cfg, SampleLossSpec& sp,
                                          double alpha = 1.0, bool alpha_saturated = false) noexcept {
    sp.target      = y;
    sp.err         = pred_discs - y;
    sp.d_theta     = 0.0;
    sp.use_sigma   = true;
    sp.use_bellman = true;

    if (cfg.loss_mode == LossMode::CalRankWdl) {
        const double tau = std::max(1e-3, static_cast<double>(cfg.wdl_tau));
        const double eff_alpha = cfg.learn_rank_alpha ? alpha : 1.0;
        const double av  = eff_alpha * pred_discs;
        const double a   = av / tau;
        const double b   = y / tau;
        const double p_v = stable_sigmoid(a);
        const double p_y = stable_sigmoid(b);
        const double l_wdl   = (tau * tau) * (stable_softplus(a) - stable_softplus(b) - p_y * (a - b));
        const double d_wdl   = eff_alpha * tau * (p_v - p_y);
        const double d_wdl_t = (cfg.learn_rank_alpha && !alpha_saturated)
            ? (av * tau * (p_v - p_y))
            : 0.0;

        const double r = y / 14.0;
        const double w_close = cfg.learn_rank_alpha
            ? (0.50 + 0.50 / (1.0 + r * r))
            : (0.20 + 0.80 / (1.0 + r * r));
        const double h_delta = cfg.learn_rank_alpha
            ? static_cast<double>(cfg.cal_huber_delta)
            : static_cast<double>(cfg.huber_delta);
        double d_hub = 0.0;
        const double l_hub = huber_loss_and_grad(pred_discs, y, h_delta, d_hub);

        double loss = static_cast<double>(cfg.wdl_weight) * l_wdl
                    + static_cast<double>(cfg.huber_cal_weight) * w_close * l_hub;
        double grad = static_cast<double>(cfg.wdl_weight) * d_wdl
                    + static_cast<double>(cfg.huber_cal_weight) * w_close * d_hub;
        double grad_th = static_cast<double>(cfg.wdl_weight) * d_wdl_t;

        if (cfg.use_sigma_weight) {
            const double exponent = std::clamp(u_sigma / 8192.0, -10.0, 10.0);
            const double sig_d = std::clamp(5.0 * std::exp(exponent), 0.5, 32.0);
            const double sr = sig_d / 12.0;
            const double w_sig = 1.0 / (1.0 + sr * sr);
            loss    *= w_sig;
            grad    *= w_sig;
            grad_th *= w_sig;
        }
        sp.l_val   = loss;
        sp.d_pred  = grad;
        sp.d_theta = grad_th;
        return;
    }

    sp.l_val = huber_loss_and_grad(pred_discs, y, cfg.huber_delta, sp.d_pred);
}

inline SampleLossSpec eval_value_loss_and_grad(const TrainingSample& s, double pred_discs,
                                               double u_sigma, const TrainConfig& cfg) noexcept {
    SampleLossSpec sp{};
    if ((s.flags & FLAG_TREESTRAP_NODE) != 0u) {
        const double search_d = static_cast<double>(s.search_score) / static_cast<double>(SCORE_UNIT);
        sp.target      = search_d;
        sp.use_bellman = false;
        const bool has_lo = (s.flags & FLAG_BOUND_LOWER) != 0u;
        const bool has_hi = (s.flags & FLAG_BOUND_UPPER) != 0u;
        const double w = static_cast<double>(cfg.treestrap_weight);
        sp.use_sigma = (has_lo && has_hi && w > 0.0);
        if (w <= 0.0) return sp;

        double dp = 0.0;
        if (has_lo && has_hi) {
            sp.l_val  = w * huber_loss_and_grad(pred_discs, search_d, cfg.huber_delta, dp);
            sp.d_pred = w * dp;
            sp.err    = pred_discs - search_d;
        } else if (has_lo && pred_discs < search_d) {
            sp.l_val  = w * huber_loss_and_grad(pred_discs, search_d, cfg.huber_delta, dp);
            sp.d_pred = w * dp;
            sp.err    = pred_discs - search_d;
        } else if (has_hi && pred_discs > search_d) {
            sp.l_val  = w * huber_loss_and_grad(pred_discs, search_d, cfg.huber_delta, dp);
            sp.d_pred = w * dp;
            sp.err    = pred_discs - search_d;
        }
        return sp;
    }

    const double y = static_cast<double>(compute_target_discs(s, cfg.lambda));
    eval_base_value_loss_and_grad(y, pred_discs, u_sigma, cfg, sp);
    return sp;
}

inline double compute_target_discs_v2(const Sample32& s) noexcept {
    if ((s.flags & S32_ENDGAME_EXACT) != 0u) {
        return q8_to_discs(s.td_anchor_q8);
    }
    const double leaf_d = q8_to_discs(s.leaf_val_q8);
    if ((s.flags & (S32_IS_LEAF_RESEARCH | S32_OFFPOLICY_TRUNC)) != 0u) {
        return leaf_d;
    }
    const double lam = static_cast<double>(s.lambda_q8) / 255.0;
    const double td_d = q8_to_discs(s.td_anchor_q8);
    return (1.0 - lam) * td_d + lam * leaf_d;
}

inline SampleLossSpec eval_value_loss_and_grad_v2(const Sample32& s, double pred_discs,
                                                  double u_sigma, const TrainConfig& cfg,
                                                  double alpha = 1.0,
                                                  bool alpha_saturated = false) noexcept {
    SampleLossSpec sp{};
    const double y = compute_target_discs_v2(s);
    eval_base_value_loss_and_grad(y, pred_discs, u_sigma, cfg, sp, alpha, alpha_saturated);
    sp.use_bellman = false;
    sp.use_sigma = (s.weight_q8 > 0u);
    const bool is_leaf = (s.flags & S32_IS_LEAF_RESEARCH) != 0u;
    const double w_s = (static_cast<double>(s.weight_q8) / 256.0)
                     * (is_leaf ? static_cast<double>(cfg.leaf_research_weight) : 1.0);
    sp.l_val   *= w_s;
    sp.d_pred  *= w_s;
    sp.d_theta *= w_s;
    return sp;
}

inline double eval_fast_loss_and_grad_v2(const Sample32& s, double fast_discs, double target,
                                         const TrainConfig& cfg, double& d_fast_out) noexcept {
    d_fast_out = 0.0;
    if (cfg.fast_loss_weight <= 0.0f || s.weight_q8 == 0u) return 0.0;
    const bool is_leaf = (s.flags & S32_IS_LEAF_RESEARCH) != 0u;
    const double w_s = (static_cast<double>(s.weight_q8) / 256.0)
                     * (is_leaf ? static_cast<double>(cfg.leaf_research_weight) : 1.0);
    const double wf = static_cast<double>(cfg.fast_loss_weight) * w_s;
    double d_raw = 0.0;
    const double l = wf * huber_loss_and_grad(fast_discs, target, cfg.huber_delta, d_raw);
    d_fast_out = wf * d_raw;
    return l;
}

struct PairLossSpec {
    double loss    = 0.0;
    double dv1     = 0.0;
    double dv2     = 0.0;
    double d_theta = 0.0;
    bool   valid   = false;
    bool   correct = false;
};

inline PairLossSpec eval_pair_rank_loss_and_grad(const Sample32& first,
                                                 const Sample32& second,
                                                 double v1,
                                                 double v2,
                                                 const TrainConfig& cfg,
                                                 double alpha = 1.0,
                                                 bool alpha_saturated = false) noexcept {
    PairLossSpec ps{};
    const double y1 = q8_to_discs(first.root_q_q8);
    const double y2 = q8_to_discs(second.root_q_q8);
    const double dy = y1 - y2;
    if (dy < static_cast<double>(cfg.pair_min_diff) ||
        dy > static_cast<double>(cfg.pair_max_diff)) {
        return ps;
    }

    const double s1 = ((first.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0 : 1.0;
    const double s2 = ((second.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0 : 1.0;
    const double dv_root = s1 * v1 - s2 * v2;

    const double y_bar = 0.5 * (y1 + y2);
    const double r_bar = y_bar / 14.0;
    const double w_close = 0.20 + 0.80 / (1.0 + r_bar * r_bar);
    const double w_s = 0.5 * static_cast<double>(
        static_cast<uint32_t>(first.weight_q8) + static_cast<uint32_t>(second.weight_q8)
    ) / 256.0;
    const double W = static_cast<double>(cfg.pair_loss_weight) * w_s * w_close;

    double g_hub = 0.0;
    const double l_hub = huber_loss_and_grad(dv_root, dy, 4.0, g_hub);

    const double eff_alpha = cfg.learn_rank_alpha ? alpha : 1.0;
    const double tau_r = std::max(1e-3, static_cast<double>(cfg.pair_rank_tau));
    const double margin = static_cast<double>(cfg.pair_margin_kappa) * std::min(dy, 4.0);
    const double z = (margin - eff_alpha * dv_root) / tau_r;
    const double l_rank = tau_r * stable_softplus(z);
    const double sig_z  = stable_sigmoid(z);
    const double g_rank = -eff_alpha * sig_z;
    const double g_rank_th = (cfg.learn_rank_alpha && !alpha_saturated)
        ? (-eff_alpha * dv_root * sig_z)
        : 0.0;

    const double c_hub  = static_cast<double>(cfg.pair_huber_coeff);
    const double c_rank = static_cast<double>(cfg.pair_rank_coeff);
    ps.loss    = W * (c_hub * l_hub + c_rank * l_rank);
    const double d_dv = W * (c_hub * g_hub + c_rank * g_rank);
    ps.dv1     = s1 * d_dv;
    ps.dv2     = -s2 * d_dv;
    ps.d_theta = W * (c_rank * g_rank_th);
    ps.valid   = true;
    ps.correct = (dv_root > 0.0);
    return ps;
}

// Disc-unit log-variance matching SIGMA_LUT:
//   sigma_score = 640 * exp(u / 8192) => sigma_discs = 5.0 * exp(u / 8192)
//   l = log(sigma_discs^2) = 2 * ln(5.0) + u / 4096
// Strict Stop-Gradient on `pred_detached`: returns d(L_sigma)/du, and NEVER touches d(pred).
inline double sigma_nll_loss_and_grad(double u_logit, double pred_detached, double target,
                                      double weight, double& d_u) noexcept {
    if (weight <= 0.0) {
        d_u = 0.0;
        return 0.0;
    }
    constexpr double kLog5Sq   = 2.0 * 1.6094379124341003; // 2 * ln(5.0)
    constexpr double kLogMin   = 2.0 * (-0.6931471805599453); // 2 * ln(0.5)
    constexpr double kLogMax   = 2.0 * 3.4657359027997265;    // 2 * ln(32.0)
    constexpr double kLogScale = 1.0 / 4096.0;

    const double l_unclamped = kLog5Sq + u_logit * kLogScale;
    const bool active = (l_unclamped > kLogMin && l_unclamped < kLogMax);
    const double l = std::clamp(l_unclamped, kLogMin, kLogMax);

    const double err = target - pred_detached;
    const double r2  = std::max(err * err, 0.25);
    const double inv_var = std::exp(-l);
    const double loss = weight * 0.5 * (l + r2 * inv_var);
    d_u = active ? (weight * 0.5 * (1.0 - r2 * inv_var) * kLogScale) : 0.0;
    return loss;
}

inline std::vector<TrainBatchItem> sample_batch_from_ring(const MmapRingBuffer& ring,
                                                          size_t batch_size,
                                                          uint64_t seed,
                                                          uint64_t window_size = 0,
                                                          double recent_ratio = 0.80) {
    std::vector<TrainBatchItem> items;
    const uint64_t sz  = ring.size();
    const uint64_t cap = ring.capacity();
    const uint64_t wp  = ring.write_pos();
    if (sz == 0 || cap == 0 || batch_size == 0) return items;
    items.reserve(batch_size);

    uint64_t st = seed ^ 0x9E3779B97F4A7C15ULL;
    auto next_u64 = [&]() -> uint64_t {
        uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    const bool use_window = (window_size > 0 && window_size < sz);
    const uint64_t ratio_thresh = static_cast<uint64_t>(std::clamp(recent_ratio, 0.0, 1.0) * 10000.0);

    for (size_t i = 0; i < batch_size; ++i) {
        uint64_t idx = 0;
        if (use_window && (next_u64() % 10000ULL) < ratio_thresh) {
            const uint64_t back = 1ULL + (next_u64() % window_size);
            idx = (wp >= back) ? (wp - back) : (wp + cap - back);
        } else {
            idx = next_u64() % sz;
        }
        TrainBatchItem it{};
        it.sample = ring.at(idx);
        if (ring.has_next_in_game(idx)) {
            it.has_next = true;
            it.next_sample = ring.at(ring.next_index(idx));
        }
        items.push_back(it);
    }
    return items;
}

inline std::vector<TrainBatchItemV2> sample_batch_v2_from_ring(const MmapRingBufferV2& ring,
                                                                size_t batch_size,
                                                                uint64_t seed,
                                                                uint64_t window_size = 0,
                                                                double recent_ratio = 0.80) {
    const auto samples = ring.sample_batch_v2(batch_size, seed, window_size, recent_ratio);
    std::vector<TrainBatchItemV2> items;
    items.reserve(samples.size());
    for (const auto& s : samples) {
        items.push_back(TrainBatchItemV2{s});
    }
    return items;
}

} // namespace detail

// =============================================================================
// Candidate A Native C++17 Trainer (FusedNTupleEval FP32 Master + Deterministic 4T)
// =============================================================================
class FusedNTupleTrainer {
public:
    using EvalT = eval::FusedNTupleEval;

    static constexpr int kNumTypes       = EvalT::kNumTypes;
    static constexpr int kNumPatterns    = EvalT::kNumPatterns;
    static constexpr int kNumKey14       = EvalT::kNumKey14;
    static constexpr int kNumFused       = EvalT::kNumFused;
    static constexpr int kFusedStates    = EvalT::kFusedStates;
    static constexpr int kRest40States   = EvalT::kRest40States;
    static constexpr int kNumPlies       = EvalT::kNumPlies;
    static constexpr int kNumEo16Blocks  = EvalT::kNumEo16Blocks;
    static constexpr size_t kSubStates   = 18225u; // 6561 + 729 + 729 + 6561 + 729 + 2187 + 729
    static constexpr size_t kSubTotal    = static_cast<size_t>(kNumEo16Blocks) * kSubStates;

    // Dense Head layout offsets (per ply: linear_bias[1] + beta[48] + w1[512] + b1[16] + w2[64] + b2[4] = 645 floats)
    static constexpr size_t kOffLinearBias = 0;
    static constexpr size_t kSizeLinearBias = kNumPlies;
    static constexpr size_t kOffBeta       = kOffLinearBias + kSizeLinearBias;
    static constexpr size_t kSizeBeta      = kNumPlies * 48;
    static constexpr size_t kOffW1         = kOffBeta + kSizeBeta;
    static constexpr size_t kSizeW1        = kNumPlies * 4 * 8 * 16; // 30,720
    static constexpr size_t kOffB1         = kOffW1 + kSizeW1;
    static constexpr size_t kSizeB1        = kNumPlies * 16;         // 960
    static constexpr size_t kOffW2         = kOffB1 + kSizeB1;
    static constexpr size_t kSizeW2        = kNumPlies * 1 * 4 * 16; // 3,840
    static constexpr size_t kOffB2         = kOffW2 + kSizeW2;
    static constexpr size_t kSizeB2        = kNumPlies * 4;          // 240
    static constexpr size_t kDenseParams   = kOffB2 + kSizeB2;       // 38,700 floats

    struct CanonMap {
        std::array<std::vector<uint32_t>, kNumTypes> to_canon;
        std::array<std::vector<int32_t>, kNumTypes>  sub_flat_idx;
        std::vector<int32_t> fused_rel_to_sub;
        std::vector<int32_t> rest_rel_to_sub;
    };

    static const CanonMap& canon_map() {
        static const CanonMap cm = build_canon_map();
        return cm;
    }

    explicit FusedNTupleTrainer(bool use_nonlinear = true)
        : use_nonlinear_(use_nonlinear) {
        allocate();
        init_phase0_zero();
    }

    bool use_nonlinear() const noexcept { return use_nonlinear_; }
    void set_use_nonlinear(bool v) noexcept { use_nonlinear_ = v; }
    bool p2_hpf_enabled() const noexcept { return p2_hpf_enabled_; }
    void set_p2_hpf_enabled(bool v) {
        p2_hpf_enabled_ = v;
        if (v) allocate_p2_hpf();
        invalidate_ema();
    }
    bool spatial_sub_enabled() const noexcept { return spatial_sub_enabled_; }
    void set_spatial_sub_enabled(bool v) {
        spatial_sub_enabled_ = v;
        if (v) allocate_spatial_sub();
        invalidate_ema();
    }
    bool ema_ready() const noexcept { return ema_initialized_; }
    void invalidate_ema() noexcept { ema_initialized_ = false; }
    uint64_t step_count() const noexcept { return step_count_; }
    void set_step_count(uint64_t s) noexcept { step_count_ = s; }

    const std::array<float, kNumEo16Blocks>& theta_rank() const noexcept { return theta_rank_; }
    std::array<float, kNumEo16Blocks>& mut_theta_rank() noexcept { return theta_rank_; }
    double alpha_rank(int blk) const noexcept {
        const int b = std::clamp(blk, 0, kNumEo16Blocks - 1);
        const double th = std::clamp(static_cast<double>(theta_rank_[static_cast<size_t>(b)]), -1.0, 1.0);
        return std::exp(th);
    }
    void alpha_rank_stats(double& min_a, double& mean_a, double& max_a) const noexcept {
        min_a = 1e9;
        max_a = -1e9;
        double sum = 0.0;
        for (int b = 0; b < kNumEo16Blocks; ++b) {
            const double a = alpha_rank(b);
            min_a = std::min(min_a, a);
            max_a = std::max(max_a, a);
            sum += a;
        }
        mean_a = sum / static_cast<double>(kNumEo16Blocks);
    }

    void decompose_to_p2hpf() {
        set_p2_hpf_enabled(true);
        std::fill(fw_glob_.begin(),  fw_glob_.end(),  0.0f);
        std::fill(fw_stage_.begin(), fw_stage_.end(), 0.0f);
        std::fill(rw_glob_.begin(),  rw_glob_.end(),  0.0f);
        std::fill(rw_stage_.begin(), rw_stage_.end(), 0.0f);

        // 1. Decompose fused_w_ across valid plies 0..59 (30 per parity, 2/4 per eo16 block)
        for (size_t rel = 0; rel < static_cast<size_t>(kFusedStates); ++rel) {
            for (int par = 0; par < 2; ++par) {
                double sum = 0.0;
                for (int p = par; p < kNumPlies; p += 2) {
                    const size_t blk = static_cast<size_t>((p / 8) * 2 + par);
                    const size_t sub = static_cast<size_t>((p / 2) & 3);
                    sum += static_cast<double>(fused_w_[(blk * kFusedStates + rel) * 4u + sub]);
                }
                fw_glob_[static_cast<size_t>(par) * kFusedStates + rel] = static_cast<float>(sum / 30.0);
            }
            for (int blk = 0; blk < kNumEo16Blocks; ++blk) {
                const int par  = blk & 1;
                const int nsub = (blk >= 14) ? 2 : 4;
                const double g_val = static_cast<double>(fw_glob_[static_cast<size_t>(par) * kFusedStates + rel]);
                double sum = 0.0;
                for (int sub = 0; sub < nsub; ++sub) {
                    const float old = fused_w_[(static_cast<size_t>(blk) * kFusedStates + rel) * 4u + static_cast<size_t>(sub)];
                    sum += static_cast<double>(old) - g_val;
                }
                const double s_val = sum / static_cast<double>(nsub);
                fw_stage_[static_cast<size_t>(blk) * kFusedStates + rel] = static_cast<float>(s_val);
                const float g_f = fw_glob_[static_cast<size_t>(par) * kFusedStates + rel];
                const float s_f = fw_stage_[static_cast<size_t>(blk) * kFusedStates + rel];
                for (int sub = 0; sub < 4; ++sub) {
                    const size_t idx = (static_cast<size_t>(blk) * kFusedStates + rel) * 4u + static_cast<size_t>(sub);
                    if (sub < nsub) {
                        const double rem = static_cast<double>(fused_w_[idx]) - static_cast<double>(g_f) - static_cast<double>(s_f);
                        fused_w_[idx] = static_cast<float>(rem);
                    } else {
                        fused_w_[idx] = 0.0f;
                    }
                }
            }
        }

        // 2. Decompose rest_w_ across plies 0..59 (30 per parity, 2/4 per eo16 block)
        for (size_t rel = 0; rel < static_cast<size_t>(kRest40States); ++rel) {
            for (int par = 0; par < 2; ++par) {
                double sum = 0.0;
                for (int p = par; p < kNumPlies; p += 2) {
                    sum += static_cast<double>(rest_w_[static_cast<size_t>(p) * kRest40States + rel]);
                }
                rw_glob_[static_cast<size_t>(par) * kRest40States + rel] = static_cast<float>(sum / 30.0);
            }
            for (int blk = 0; blk < kNumEo16Blocks; ++blk) {
                const int par    = blk & 1;
                const int p_base = (blk / 2) * 8 + par;
                const int nsub   = (blk >= 14) ? 2 : 4;
                const double g_val = static_cast<double>(rw_glob_[static_cast<size_t>(par) * kRest40States + rel]);
                double sum = 0.0;
                for (int sub = 0; sub < nsub; ++sub) {
                    const int p = p_base + sub * 2;
                    sum += static_cast<double>(rest_w_[static_cast<size_t>(p) * kRest40States + rel]) - g_val;
                }
                const double s_val = sum / static_cast<double>(nsub);
                rw_stage_[static_cast<size_t>(blk) * kRest40States + rel] = static_cast<float>(s_val);
                const float g_f = rw_glob_[static_cast<size_t>(par) * kRest40States + rel];
                const float s_f = rw_stage_[static_cast<size_t>(blk) * kRest40States + rel];
                for (int sub = 0; sub < nsub; ++sub) {
                    const int p = p_base + sub * 2;
                    const size_t idx = static_cast<size_t>(p) * kRest40States + rel;
                    const double rem = static_cast<double>(rest_w_[idx]) - static_cast<double>(g_f) - static_cast<double>(s_f);
                    rest_w_[idx] = static_cast<float>(rem);
                }
            }
        }

        reset_optimizer();
    }

    void init_ema_from_weights() {
        ema_fw_ = fused_w_;
        ema_fh_ = fused_h_;
        ema_rw_ = rest_w_;
        ema_d_  = dense_;
        const uint32_t cur = static_cast<uint32_t>(step_count_);
        ema_st_fw_.assign(fused_w_.size(), cur);
        ema_st_fh_.assign(fused_h_.size(), cur);
        ema_st_rw_.assign(rest_w_.size(),  cur);
        ema_st_d_.assign(dense_.size(),    cur);
        if (p2_hpf_enabled_) {
            ema_fw_glob_  = fw_glob_;
            ema_fw_stage_ = fw_stage_;
            ema_rw_glob_  = rw_glob_;
            ema_rw_stage_ = rw_stage_;
            ema_st_fw_glob_.assign(fw_glob_.size(),   cur);
            ema_st_fw_stage_.assign(fw_stage_.size(), cur);
            ema_st_rw_glob_.assign(rw_glob_.size(),   cur);
            ema_st_rw_stage_.assign(rw_stage_.size(), cur);
        } else {
            ema_fw_glob_.clear();  ema_st_fw_glob_.clear();
            ema_fw_stage_.clear(); ema_st_fw_stage_.clear();
            ema_rw_glob_.clear();  ema_st_rw_glob_.clear();
            ema_rw_stage_.clear(); ema_st_rw_stage_.clear();
        }
        if (spatial_sub_enabled_) {
            ema_sub_w_ = sub_w_;
            ema_st_sub_.assign(sub_w_.size(), cur);
        } else {
            ema_sub_w_.clear();
            ema_st_sub_.clear();
        }
        ema_initialized_ = true;
    }

    void sync_ema_all(float ema_decay) {
        if (!ema_initialized_) {
            init_ema_from_weights();
            return;
        }
        const double d     = std::clamp(static_cast<double>(ema_decay), 1e-6, 0.999999);
        const double log_d = std::log(d);
        const uint32_t cur = static_cast<uint32_t>(step_count_);
        auto sync_arr = [&](const std::vector<float>& w, std::vector<float>& e, std::vector<uint32_t>& st) {
            for (size_t i = 0; i < w.size(); ++i) {
                const uint32_t dt = cur - st[i];
                if (dt > 0u) {
                    const double a = std::exp(log_d * static_cast<double>(dt));
                    e[i]  = static_cast<float>(a * static_cast<double>(e[i]) + (1.0 - a) * static_cast<double>(w[i]));
                    st[i] = cur;
                }
            }
        };
        sync_arr(fused_w_, ema_fw_, ema_st_fw_);
        sync_arr(fused_h_, ema_fh_, ema_st_fh_);
        sync_arr(rest_w_,  ema_rw_, ema_st_rw_);
        sync_arr(dense_,   ema_d_,  ema_st_d_);
        if (p2_hpf_enabled_) {
            sync_arr(fw_glob_,  ema_fw_glob_,  ema_st_fw_glob_);
            sync_arr(fw_stage_, ema_fw_stage_, ema_st_fw_stage_);
            sync_arr(rw_glob_,  ema_rw_glob_,  ema_st_rw_glob_);
            sync_arr(rw_stage_, ema_rw_stage_, ema_st_rw_stage_);
        }
        if (spatial_sub_enabled_) {
            sync_arr(sub_w_, ema_sub_w_, ema_st_sub_);
        }
    }

    void init_phase0_zero() {
        std::fill(fused_w_.begin(), fused_w_.end(), 0.0f);
        std::fill(fused_h_.begin(), fused_h_.end(), 0.0f);
        std::fill(rest_w_.begin(),  rest_w_.end(),  0.0f);
        std::fill(dense_.begin(),   dense_.end(),   0.0f);
        theta_rank_.fill(0.0f);
        if (p2_hpf_enabled_) {
            std::fill(fw_glob_.begin(),  fw_glob_.end(),  0.0f);
            std::fill(fw_stage_.begin(), fw_stage_.end(), 0.0f);
            std::fill(rw_glob_.begin(),  rw_glob_.end(),  0.0f);
            std::fill(rw_stage_.begin(), rw_stage_.end(), 0.0f);
        }
        if (spatial_sub_enabled_) {
            std::fill(sub_w_.begin(), sub_w_.end(), 0.0f);
        }
        clear_eb_base_counts();
        reset_optimizer();
    }

    // Dead-zero safe Phase 2 initialization:
    // Randomize hidden h[8], w1, and slightly positive b1 while keeping output beta=0, w2=0, b2=0
    // (preserving existing trained linear weights when called on an existing Phase 0/1 model,
    // or starting from linear=0).
    void init_phase2_nonlinear(uint64_t seed, bool reset_linear = false) {
        if (reset_linear) {
            std::fill(fused_w_.begin(), fused_w_.end(), 0.0f);
            std::fill(rest_w_.begin(),  rest_w_.end(),  0.0f);
            std::fill_n(dense_.begin() + kOffLinearBias, kSizeLinearBias, 0.0f);
            theta_rank_.fill(0.0f);
            if (p2_hpf_enabled_) {
                std::fill(fw_glob_.begin(),  fw_glob_.end(),  0.0f);
                std::fill(fw_stage_.begin(), fw_stage_.end(), 0.0f);
                std::fill(rw_glob_.begin(),  rw_glob_.end(),  0.0f);
                std::fill(rw_stage_.begin(), rw_stage_.end(), 0.0f);
            }
            if (spatial_sub_enabled_) {
                std::fill(sub_w_.begin(), sub_w_.end(), 0.0f);
            }
            clear_eb_base_counts();
        }
        uint64_t st = seed ^ 0xA2A20001ULL;
        auto rng = [&]() -> uint64_t {
            uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        auto rand_sym = [&](float mag) -> float {
            const double u = static_cast<double>(rng() >> 11) * (1.0 / static_cast<double>(1ULL << 53));
            return static_cast<float>((u * 2.0 - 1.0) * mag);
        };

        const auto& tbl = EvalT::tables();
        const auto& cmap = canon_map();
        for (int blk = 0; blk < kNumEo16Blocks; ++blk) {
            for (int tid = 0; tid < kNumTypes; ++tid) {
                const auto& ts = tbl.types[tid];
                if (ts.group >= 2) continue;
                const size_t base = static_cast<size_t>(blk) * kFusedStates + ts.table_offset;
                for (uint32_t s = 0; s < ts.state_count; ++s) {
                    const uint32_t c = cmap.to_canon[tid][s];
                    if (c == s) {
                        for (int k = 0; k < 8; ++k) {
                            fused_h_[(base + s) * 8u + static_cast<size_t>(k)] = rand_sym(18.0f);
                        }
                    } else {
                        for (int k = 0; k < 8; ++k) {
                            fused_h_[(base + s) * 8u + static_cast<size_t>(k)] =
                                fused_h_[(base + c) * 8u + static_cast<size_t>(k)];
                        }
                    }
                }
            }
        }

        std::fill_n(dense_.begin() + kOffBeta, kSizeBeta, 0.0f);
        for (size_t i = 0; i < kSizeW1; ++i) {
            dense_[kOffW1 + i] = rand_sym(24.0f);
        }
        std::fill_n(dense_.begin() + kOffB1, kSizeB1, 1024.0f); // positive bias prevents dead SCReLU
        std::fill_n(dense_.begin() + kOffW2, kSizeW2, 0.0f);
        std::fill_n(dense_.begin() + kOffB2, kSizeB2, 0.0f);
        reset_optimizer();
    }

    // Non-zero output layer randomization for numerical finite-difference gradient verification.
    void randomize_all_for_grad_check(uint64_t seed) {
        init_phase2_nonlinear(seed, true);
        uint64_t st = seed ^ 0x6AAD7E57ULL;
        auto rng = [&]() -> float {
            uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z ^= (z >> 31);
            const double u = static_cast<double>(z >> 11) * (1.0 / static_cast<double>(1ULL << 53));
            return static_cast<float>(u * 2.0 - 1.0);
        };
        const auto& tbl = EvalT::tables();
        const auto& cmap = canon_map();
        for (int blk = 0; blk < kNumEo16Blocks; ++blk) {
            for (int tid = 0; tid < kNumTypes; ++tid) {
                const auto& ts = tbl.types[tid];
                if (ts.group >= 2) continue;
                const size_t base = static_cast<size_t>(blk) * kFusedStates + ts.table_offset;
                for (uint32_t s = 0; s < ts.state_count; ++s) {
                    const uint32_t c = cmap.to_canon[tid][s];
                    for (int sub = 0; sub < 4; ++sub) {
                        fused_w_[(base + s) * 4u + static_cast<size_t>(sub)] =
                            (c == s) ? (rng() * 120.0f) : fused_w_[(base + c) * 4u + static_cast<size_t>(sub)];
                    }
                }
            }
        }
        for (int p = 0; p < kNumPlies; ++p) {
            for (int tid = 0; tid < kNumTypes; ++tid) {
                const auto& ts = tbl.types[tid];
                if (ts.group < 2) continue;
                const size_t base = static_cast<size_t>(p) * kRest40States + ts.table_offset;
                for (uint32_t s = 0; s < ts.state_count; ++s) {
                    const uint32_t c = cmap.to_canon[tid][s];
                    rest_w_[base + s] = (c == s) ? (rng() * 120.0f) : rest_w_[base + c];
                }
            }
        }
        for (size_t i = 0; i < kSizeLinearBias; ++i) dense_[kOffLinearBias + i] = rng() * 100.0f;
        for (size_t i = 0; i < kSizeBeta; ++i) dense_[kOffBeta + i] = rng() * 64.0f;
        for (int p = 0; p < kNumPlies; ++p) {
            for (int o = 0; o < 2; ++o) {
                for (int in = 0; in < 16; ++in) {
                    dense_[kOffW2 + static_cast<size_t>(p) * 64u + eval::sdot_weight_offset(16, o, in)] =
                        rng() * 24.0f;
                }
            }
            dense_[kOffB2 + static_cast<size_t>(p) * 4u + 0u] = rng() * 128.0f;
            dense_[kOffB2 + static_cast<size_t>(p) * 4u + 1u] = rng() * 256.0f;
        }
        if (spatial_sub_enabled_) {
            for (size_t i = 0; i < sub_w_.size(); ++i) {
                sub_w_[i] = rng() * 30.0f;
            }
        }
        if (p2_hpf_enabled_) {
            decompose_to_p2hpf();
        } else {
            invalidate_ema();
        }
    }

    void reset_optimizer() {
        std::fill(m_fw_.begin(), m_fw_.end(), 0.0f);
        std::fill(v_fw_.begin(), v_fw_.end(), 0.0f);
        std::fill(t_fw_.begin(), t_fw_.end(), static_cast<uint16_t>(0));
        std::fill(m_fh_.begin(), m_fh_.end(), 0.0f);
        std::fill(v_fh_.begin(), v_fh_.end(), 0.0f);
        std::fill(t_fh_.begin(), t_fh_.end(), static_cast<uint16_t>(0));
        std::fill(m_rw_.begin(), m_rw_.end(), 0.0f);
        std::fill(v_rw_.begin(), v_rw_.end(), 0.0f);
        std::fill(t_rw_.begin(), t_rw_.end(), static_cast<uint16_t>(0));
        std::fill(m_d_.begin(),  m_d_.end(),  0.0f);
        std::fill(v_d_.begin(),  v_d_.end(),  0.0f);
        std::fill(t_d_.begin(),  t_d_.end(),  static_cast<uint16_t>(0));
        m_theta_.fill(0.0f);
        v_theta_.fill(0.0f);
        t_theta_.fill(0u);
        if (p2_hpf_enabled_) {
            std::fill(m_fw_glob_.begin(),  m_fw_glob_.end(),  0.0f);
            std::fill(v_fw_glob_.begin(),  v_fw_glob_.end(),  0.0f);
            std::fill(t_fw_glob_.begin(),  t_fw_glob_.end(),  static_cast<uint16_t>(0));
            std::fill(m_fw_stage_.begin(), m_fw_stage_.end(), 0.0f);
            std::fill(v_fw_stage_.begin(), v_fw_stage_.end(), 0.0f);
            std::fill(t_fw_stage_.begin(), t_fw_stage_.end(), static_cast<uint16_t>(0));
            std::fill(m_rw_glob_.begin(),  m_rw_glob_.end(),  0.0f);
            std::fill(v_rw_glob_.begin(),  v_rw_glob_.end(),  0.0f);
            std::fill(t_rw_glob_.begin(),  t_rw_glob_.end(),  static_cast<uint16_t>(0));
            std::fill(m_rw_stage_.begin(), m_rw_stage_.end(), 0.0f);
            std::fill(v_rw_stage_.begin(), v_rw_stage_.end(), 0.0f);
            std::fill(t_rw_stage_.begin(), t_rw_stage_.end(), static_cast<uint16_t>(0));
        }
        if (spatial_sub_enabled_) {
            std::fill(m_sub_.begin(), m_sub_.end(), 0.0f);
            std::fill(v_sub_.begin(), v_sub_.end(), 0.0f);
            std::fill(t_sub_.begin(), t_sub_.end(), static_cast<uint16_t>(0));
        }
        step_count_ = 0;
        invalidate_ema();
    }

    struct ForwardOut {
        double pred_discs = 0.0;
        double u_sigma    = 0.0;
        double fast_discs = 0.0;
    };

    ForwardOut forward_fp32(uint64_t P, uint64_t O, int ply, bool qat = false,
                            bool use_ema = false,
                            float eb_kf = 0.0f, float eb_ks = 0.0f) const noexcept {
        ForwardCache fc{};
        return forward_with_cache(P, O, ply, qat, fc, use_ema, eb_kf, eb_ks);
    }

    double eval_sample_loss(const TrainBatchItem& item, const TrainConfig& cfg) const noexcept {
        const auto fo = forward_fp32(item.sample.P, item.sample.O, item.sample.ply, cfg.qat_enabled);
        const auto spec = detail::eval_value_loss_and_grad(item.sample, fo.pred_discs, fo.u_sigma, cfg);
        double d_u = 0.0;
        const double l_sig = spec.use_sigma
            ? detail::sigma_nll_loss_and_grad(fo.u_sigma, fo.pred_discs, spec.target, cfg.sigma_loss_weight, d_u)
            : 0.0;
        double l_bell = 0.0;
        if (spec.use_bellman && cfg.bellman_weight > 0.0f && item.has_next) {
            const auto fo_nxt = forward_fp32(item.next_sample.P, item.next_sample.O,
                                             item.next_sample.ply, cfg.qat_enabled);
            const double sign = ((item.next_sample.flags & FLAG_AFTER_PASS) != 0u) ? 1.0 : -1.0;
            double d_dummy = 0.0;
            l_bell = static_cast<double>(cfg.bellman_weight) *
                     detail::huber_loss_and_grad(fo.pred_discs, sign * fo_nxt.pred_discs,
                                                 cfg.huber_delta, d_dummy);
        }
        return spec.l_val + l_sig + l_bell;
    }

    double eval_sample_loss_v2(const TrainBatchItemV2& item, const TrainConfig& cfg) const noexcept {
        const auto fo = forward_fp32(item.sample.P, item.sample.O, item.sample.ply, cfg.qat_enabled);
        bool sat = false;
        const double alpha = alpha_for_ply(item.sample.ply, cfg, sat);
        const auto spec = detail::eval_value_loss_and_grad_v2(
            item.sample, fo.pred_discs, fo.u_sigma, cfg, alpha, sat
        );
        double d_u = 0.0;
        const double sig_w = static_cast<double>(cfg.sigma_loss_weight)
                           * (static_cast<double>(item.sample.weight_q8) / 256.0);
        const double l_sig = spec.use_sigma
            ? detail::sigma_nll_loss_and_grad(fo.u_sigma, fo.pred_discs, spec.target, sig_w, d_u)
            : 0.0;
        double d_fast_dummy = 0.0;
        const double l_fast = detail::eval_fast_loss_and_grad_v2(
            item.sample, fo.fast_discs, spec.target, cfg, d_fast_dummy
        );
        return spec.l_val + l_sig + l_fast;
    }

    BatchMetrics train_step(const std::vector<TrainBatchItem>& batch, const TrainConfig& cfg) {
        return run_batch_step(batch, cfg, [&](const TrainBatchItem& it, double inv_b, ThreadWork& tw) {
            accumulate_sample_grad(it, cfg, inv_b, tw);
        });
    }

    double eval_pair_loss(const Sample32Pair& pr, const TrainConfig& cfg) const noexcept {
        if (!cfg.pair_rank_enabled) return 0.0;
        const auto fo1 = forward_fp32(pr.first.P,  pr.first.O,  pr.first.ply,  cfg.qat_enabled);
        const auto fo2 = forward_fp32(pr.second.P, pr.second.O, pr.second.ply, cfg.qat_enabled);
        bool sat = false;
        const double alpha = alpha_for_ply(pr.first.ply, cfg, sat);
        return detail::eval_pair_rank_loss_and_grad(
            pr.first, pr.second, fo1.pred_discs, fo2.pred_discs, cfg, alpha, sat
        ).loss;
    }

    double eval_batch_loss_v2(const std::vector<TrainBatchItemV2>& batch,
                              const std::vector<Sample32Pair>* pair_batch,
                              const TrainConfig& cfg) const noexcept {
        double total = 0.0;
        if (!batch.empty()) {
            const size_t B = batch.size();
            const double inv_b = 1.0 / static_cast<double>(B);
            std::vector<CachedV2Item> cache(B);
            for (size_t i = 0; i < B; ++i) {
                const auto& s = batch[i].sample;
                auto& item = cache[i];
                const auto fo = forward_with_cache(s.P, s.O, s.ply, cfg.qat_enabled, item.fc);
                bool sat = false;
                const double alpha = alpha_for_ply(s.ply, cfg, sat);
                item.spec = detail::eval_value_loss_and_grad_v2(s, fo.pred_discs, fo.u_sigma, cfg, alpha, sat);
                double d_u = 0.0;
                const double sig_w = static_cast<double>(cfg.sigma_loss_weight)
                                   * (static_cast<double>(s.weight_q8) / 256.0);
                const double l_sig = item.spec.use_sigma
                    ? detail::sigma_nll_loss_and_grad(fo.u_sigma, fo.pred_discs, item.spec.target, sig_w, d_u)
                    : 0.0;
                double d_fast_dummy = 0.0;
                const double l_fast = detail::eval_fast_loss_and_grad_v2(
                    s, fo.fast_discs, item.spec.target, cfg, d_fast_dummy
                );
                item.eo16_blk = item.fc.eo16_blk;
                item.is_root_for_slope = ((s.flags & S32_IS_LEAF_RESEARCH) == 0u && s.weight_q8 > 0u);
                total += (item.spec.l_val + l_sig + l_fast) * inv_b;
            }
            if (cfg.slope_reg_lambda > 0.0f) {
                double l_slope = 0.0, s_val = 1.0;
                compute_slope_reg_on_span(cache.data(), B, cfg, false, l_slope, s_val);
                total += l_slope;
            }
        }
        if (cfg.pair_rank_enabled && pair_batch != nullptr && !pair_batch->empty()) {
            const double inv_p = 1.0 / static_cast<double>(pair_batch->size());
            for (const auto& pr : *pair_batch) {
                total += eval_pair_loss(pr, cfg) * inv_p;
            }
        }
        return total;
    }

    BatchMetrics train_step_v2(const std::vector<TrainBatchItemV2>& batch,
                               const TrainConfig& cfg,
                               const std::vector<Sample32Pair>* pair_batch = nullptr) {
        const bool has_pairs = (cfg.pair_rank_enabled && pair_batch != nullptr && !pair_batch->empty());
        if (batch.empty() && !has_pairs) return BatchMetrics{};

        const int nthreads = std::max(1, cfg.num_threads);
        const size_t B = batch.size();
        const size_t P = has_pairs ? pair_batch->size() : 0u;
        const int active_threads = std::min<int>(nthreads, static_cast<int>(std::max(B, P)));

        ensure_workspace(active_threads);
        if (has_pairs) ensure_pair_workspace(active_threads);

        auto clear_tw = [&](ThreadWork& tw) {
            std::fill(tw.dense_g.begin(), tw.dense_g.end(), 0.0);
            tw.theta_g_list.clear();
            for (int s = 0; s < 4; ++s) {
                tw.fw_g[s].clear();
                tw.fh_g[s].clear();
                tw.rw_g[s].clear();
                if (p2_hpf_enabled_) {
                    tw.fw_glob_g[s].clear();
                    tw.fw_stage_g[s].clear();
                    tw.rw_glob_g[s].clear();
                    tw.rw_stage_g[s].clear();
                }
                if (spatial_sub_enabled_) {
                    tw.sub_g[s].clear();
                }
            }
            tw.metrics = BatchMetrics{};
        };

        const bool use_slope_reg = (cfg.slope_reg_lambda > 0.0f && B > 0u);
        double slope_loss_val = 0.0;
        double batch_slope_val = 1.0;

        if (!use_slope_reg) {
            auto compute_chunk = [&](int tid) {
                auto& tw = work_[static_cast<size_t>(tid)];
                clear_tw(tw);
                if (B > 0u) {
                    const size_t beg = (B * static_cast<size_t>(tid)) / static_cast<size_t>(active_threads);
                    const size_t end = (B * static_cast<size_t>(tid + 1)) / static_cast<size_t>(active_threads);
                    const double inv_b = 1.0 / static_cast<double>(B);
                    for (size_t i = beg; i < end; ++i) {
                        accumulate_sample_grad_v2(batch[i], cfg, inv_b, tw);
                    }
                }
                if (has_pairs) {
                    auto& ptw = pair_work_[static_cast<size_t>(tid)];
                    clear_tw(ptw);
                    const size_t pbeg = (P * static_cast<size_t>(tid)) / static_cast<size_t>(active_threads);
                    const size_t pend = (P * static_cast<size_t>(tid + 1)) / static_cast<size_t>(active_threads);
                    const double inv_p = 1.0 / static_cast<double>(P);
                    for (size_t i = pbeg; i < pend; ++i) {
                        accumulate_pair_grad((*pair_batch)[i], cfg, inv_p, ptw);
                    }
                }
            };
            if (active_threads == 1) {
                compute_chunk(0);
            } else {
                ensure_pool(active_threads);
                pool_.ptr->run(compute_chunk);
            }
        } else {
            // Two-phase deterministic cached pass: single forward pass + deterministic slope barrier
            auto compute_phase1 = [&](int tid) {
                auto& tw = work_[static_cast<size_t>(tid)];
                clear_tw(tw);
                const size_t beg = (B * static_cast<size_t>(tid)) / static_cast<size_t>(active_threads);
                const size_t end = (B * static_cast<size_t>(tid + 1)) / static_cast<size_t>(active_threads);
                const double inv_b = 1.0 / static_cast<double>(B);
                tw.cached_v2.resize(end - beg);
                for (size_t i = beg; i < end; ++i) {
                    forward_sample_v2_cached(batch[i], cfg, inv_b, tw.cached_v2[i - beg], tw.metrics);
                }
                if (has_pairs) {
                    auto& ptw = pair_work_[static_cast<size_t>(tid)];
                    clear_tw(ptw);
                    const size_t pbeg = (P * static_cast<size_t>(tid)) / static_cast<size_t>(active_threads);
                    const size_t pend = (P * static_cast<size_t>(tid + 1)) / static_cast<size_t>(active_threads);
                    const double inv_p = 1.0 / static_cast<double>(P);
                    for (size_t i = pbeg; i < pend; ++i) {
                        accumulate_pair_grad((*pair_batch)[i], cfg, inv_p, ptw);
                    }
                }
            };
            if (active_threads == 1) {
                compute_phase1(0);
            } else {
                ensure_pool(active_threads);
                pool_.ptr->run(compute_phase1);
            }

            compute_slope_reg_barrier(active_threads, cfg, slope_loss_val, batch_slope_val);

            auto compute_phase2 = [&](int tid) {
                auto& tw = work_[static_cast<size_t>(tid)];
                const double inv_b = 1.0 / static_cast<double>(B);
                for (const auto& item : tw.cached_v2) {
                    if (cfg.learn_rank_alpha && item.spec.d_theta != 0.0) {
                        tw.theta_g_list.push_back(SparseKV{static_cast<uint32_t>(item.eo16_blk), item.spec.d_theta * inv_b});
                    }
                    const double d_pred_tot = item.spec.d_pred * inv_b + item.g_slope;
                    const double d_fast_tot = item.d_fast * inv_b;
                    if (d_pred_tot != 0.0 || item.d_u != 0.0 || d_fast_tot != 0.0) {
                        backward_from_cache(item.fc, d_pred_tot, item.d_u * inv_b, cfg, tw, d_fast_tot);
                    }
                }
            };
            if (active_threads == 1) {
                compute_phase2(0);
            } else {
                ensure_pool(active_threads);
                pool_.ptr->run(compute_phase2);
            }
        }

        BatchMetrics metrics{};
        metrics.slope_loss  = slope_loss_val;
        metrics.batch_slope = batch_slope_val;
        metrics.total_loss  += slope_loss_val;
        for (int tid = 0; tid < active_threads; ++tid) {
            const auto& m = work_[static_cast<size_t>(tid)].metrics;
            metrics.total_loss      += m.total_loss;
            metrics.value_loss      += m.value_loss;
            metrics.sigma_loss      += m.sigma_loss;
            metrics.fast_loss       += m.fast_loss;
            metrics.rmse_discs      += m.rmse_discs;
            metrics.mae_discs       += m.mae_discs;
            metrics.root_rmse_discs += m.root_rmse_discs;
            metrics.leaf_rmse_discs += m.leaf_rmse_discs;
            metrics.root_count      += m.root_count;
            metrics.leaf_count      += m.leaf_count;
            if (has_pairs) {
                const auto& pm = pair_work_[static_cast<size_t>(tid)].metrics;
                metrics.pair_loss     += pm.pair_loss;
                metrics.total_loss    += pm.total_loss;
                metrics.pair_rank_acc += pm.pair_rank_acc;
                metrics.pair_count    += pm.pair_count;
            }
        }
        if (B > 0u) {
            metrics.rmse_discs = std::sqrt(metrics.rmse_discs / static_cast<double>(B));
            metrics.mae_discs /= static_cast<double>(B);
        }
        metrics.root_rmse_discs = (metrics.root_count > 0)
            ? std::sqrt(metrics.root_rmse_discs / static_cast<double>(metrics.root_count))
            : 0.0;
        metrics.leaf_rmse_discs = (metrics.leaf_count > 0)
            ? std::sqrt(metrics.leaf_rmse_discs / static_cast<double>(metrics.leaf_count))
            : 0.0;
        metrics.pair_rank_acc = (metrics.pair_count > 0)
            ? (metrics.pair_rank_acc / static_cast<double>(metrics.pair_count))
            : 0.0;

        apply_sharded_updates(active_threads, cfg, has_pairs);
        return metrics;
    }

    // Analytical gradients for finite-difference verification on single/small batches.
    struct FullGrad {
        std::vector<double> fused_w;
        std::vector<double> fused_h;
        std::vector<double> rest_w;
        std::vector<double> dense;
        std::vector<double> fw_glob;
        std::vector<double> fw_stage;
        std::vector<double> rw_glob;
        std::vector<double> rw_stage;
        std::vector<double> sub_w;
        std::array<double, kNumEo16Blocks> theta_rank{};
    };

    FullGrad compute_analytical_gradients(const std::vector<TrainBatchItem>& batch,
                                          const TrainConfig& cfg) {
        ThreadWork tw{};
        tw.dense_g.assign(kDenseParams, 0.0);
        if (!batch.empty()) {
            const double inv_b = 1.0 / static_cast<double>(batch.size());
            for (const auto& it : batch) {
                accumulate_sample_grad(it, cfg, inv_b, tw);
            }
        }
        return flatten_thread_work(tw);
    }

    FullGrad compute_analytical_gradients_pair(const std::vector<Sample32Pair>& pairs,
                                               const TrainConfig& cfg) {
        ThreadWork tw{};
        tw.dense_g.assign(kDenseParams, 0.0);
        if (!pairs.empty()) {
            const double inv_p = 1.0 / static_cast<double>(pairs.size());
            for (const auto& pr : pairs) {
                accumulate_pair_grad(pr, cfg, inv_p, tw);
            }
        }
        return flatten_thread_work(tw);
    }

    FullGrad compute_analytical_gradients_v2(const std::vector<TrainBatchItemV2>& batch,
                                             const std::vector<Sample32Pair>* pair_batch,
                                             const TrainConfig& cfg) {
        ThreadWork tw{};
        tw.dense_g.assign(kDenseParams, 0.0);
        if (!batch.empty()) {
            const size_t B = batch.size();
            const double inv_b = 1.0 / static_cast<double>(B);
            if (cfg.slope_reg_lambda > 0.0f) {
                tw.cached_v2.resize(B);
                for (size_t i = 0; i < B; ++i) {
                    forward_sample_v2_cached(batch[i], cfg, inv_b, tw.cached_v2[i], tw.metrics);
                }
                double l_slope = 0.0, s_val = 1.0;
                compute_slope_reg_on_span(tw.cached_v2.data(), B, cfg, true, l_slope, s_val);
                for (const auto& item : tw.cached_v2) {
                    if (cfg.learn_rank_alpha && item.spec.d_theta != 0.0) {
                        tw.theta_g_list.push_back(SparseKV{static_cast<uint32_t>(item.eo16_blk), item.spec.d_theta * inv_b});
                    }
                    const double d_pred_tot = item.spec.d_pred * inv_b + item.g_slope;
                    const double d_fast_tot = item.d_fast * inv_b;
                    if (d_pred_tot != 0.0 || item.d_u != 0.0 || d_fast_tot != 0.0) {
                        backward_from_cache(item.fc, d_pred_tot, item.d_u * inv_b, cfg, tw, d_fast_tot);
                    }
                }
            } else {
                for (size_t i = 0; i < B; ++i) {
                    accumulate_sample_grad_v2(batch[i], cfg, inv_b, tw);
                }
            }
        }
        if (cfg.pair_rank_enabled && pair_batch != nullptr && !pair_batch->empty()) {
            const double inv_p = 1.0 / static_cast<double>(pair_batch->size());
            for (const auto& pr : *pair_batch) {
                accumulate_pair_grad(pr, cfg, inv_p, tw);
            }
        }
        return flatten_thread_work(tw);
    }

    // Read/write direct accessors for quantize.hpp
    const std::vector<float>&    fused_w()      const noexcept { return fused_w_; }
    const std::vector<float>&    fused_h()      const noexcept { return fused_h_; }
    const std::vector<float>&    rest_w()       const noexcept { return rest_w_; }
    const std::vector<float>&    dense()        const noexcept { return dense_; }
    const std::vector<float>&    fw_glob()      const noexcept { return fw_glob_; }
    const std::vector<float>&    fw_stage()     const noexcept { return fw_stage_; }
    const std::vector<float>&    rw_glob()      const noexcept { return rw_glob_; }
    const std::vector<float>&    rw_stage()     const noexcept { return rw_stage_; }
    const std::vector<float>&    sub_w()        const noexcept { return sub_w_; }
    const std::vector<float>&    ema_fw()       const noexcept { return ema_fw_; }
    const std::vector<float>&    ema_fh()       const noexcept { return ema_fh_; }
    const std::vector<float>&    ema_rw()       const noexcept { return ema_rw_; }
    const std::vector<float>&    ema_dense()    const noexcept { return ema_d_; }
    const std::vector<float>&    ema_fw_glob()  const noexcept { return ema_fw_glob_; }
    const std::vector<float>&    ema_fw_stage() const noexcept { return ema_fw_stage_; }
    const std::vector<float>&    ema_rw_glob()  const noexcept { return ema_rw_glob_; }
    const std::vector<float>&    ema_rw_stage() const noexcept { return ema_rw_stage_; }
    const std::vector<float>&    ema_sub_w()    const noexcept { return ema_sub_w_; }
    const std::vector<uint16_t>& t_fw()         const noexcept { return t_fw_; }
    const std::vector<uint16_t>& t_rw()         const noexcept { return t_rw_; }
    const std::vector<uint16_t>& t_fw_stage()   const noexcept { return t_fw_stage_; }
    const std::vector<uint16_t>& t_rw_stage()   const noexcept { return t_rw_stage_; }
    std::vector<float>& mut_fused_w()  noexcept { return fused_w_; }
    std::vector<float>& mut_fused_h()  noexcept { return fused_h_; }
    std::vector<float>& mut_rest_w()   noexcept { return rest_w_; }
    std::vector<float>& mut_dense()    noexcept { return dense_; }
    std::vector<float>& mut_fw_glob()  noexcept { return fw_glob_; }
    std::vector<float>& mut_fw_stage() noexcept { return fw_stage_; }
    std::vector<float>& mut_rw_glob()  noexcept { return rw_glob_; }
    std::vector<float>& mut_rw_stage() noexcept { return rw_stage_; }
    std::vector<float>& mut_sub_w()    noexcept { return sub_w_; }

    uint16_t eb_count_fw(size_t i) const noexcept {
        const uint32_t s = static_cast<uint32_t>(t_fw_[i])
                         + (eb_base_fw_.empty() ? 0u : static_cast<uint32_t>(eb_base_fw_[i]));
        return static_cast<uint16_t>(std::min<uint32_t>(s, 65535u));
    }
    uint16_t eb_count_rw(size_t i) const noexcept {
        const uint32_t s = static_cast<uint32_t>(t_rw_[i])
                         + (eb_base_rw_.empty() ? 0u : static_cast<uint32_t>(eb_base_rw_[i]));
        return static_cast<uint16_t>(std::min<uint32_t>(s, 65535u));
    }
    uint16_t eb_count_fw_stage(size_t i) const noexcept {
        const uint32_t base = t_fw_stage_.empty() ? 0u : static_cast<uint32_t>(t_fw_stage_[i]);
        const uint32_t prev = eb_base_fw_stage_.empty() ? 0u : static_cast<uint32_t>(eb_base_fw_stage_[i]);
        return static_cast<uint16_t>(std::min<uint32_t>(base + prev, 65535u));
    }
    uint16_t eb_count_rw_stage(size_t i) const noexcept {
        const uint32_t base = t_rw_stage_.empty() ? 0u : static_cast<uint32_t>(t_rw_stage_[i]);
        const uint32_t prev = eb_base_rw_stage_.empty() ? 0u : static_cast<uint32_t>(eb_base_rw_stage_[i]);
        return static_cast<uint16_t>(std::min<uint32_t>(base + prev, 65535u));
    }
    void clear_eb_base_counts() noexcept {
        eb_base_fw_.clear();
        eb_base_rw_.clear();
        eb_base_fw_stage_.clear();
        eb_base_rw_stage_.clear();
    }
    void set_eb_base_counts(std::vector<uint16_t> fw,
                            std::vector<uint16_t> rw,
                            std::vector<uint16_t> fws,
                            std::vector<uint16_t> rws) noexcept {
        eb_base_fw_       = std::move(fw);
        eb_base_rw_       = std::move(rw);
        eb_base_fw_stage_ = std::move(fws);
        eb_base_rw_stage_ = std::move(rws);
    }

private:
    struct SparseKV {
        uint32_t idx;
        double   val;
    };

    struct ForwardCache {
        int ply_c = 0;
        int eo16_blk = 0;
        int sub = 0;
        uint32_t fused_canon[kNumFused]{};
        uint32_t fused_rel[kNumFused]{};
        uint32_t rest_canon[40]{};
        uint32_t rest_rel[40]{};
        int32_t  pat_sub_idx[kNumPatterns]{};
        double a[4][8]{};
        bool   a_active[4][8]{};
        double terms[48]{};
        double mlp_in[32]{};
        double u1[16]{};
        bool   u1_active[16]{};
        double h1_act[16]{};
        double pred_discs = 0.0;
        double u_sigma    = 0.0;
        double fast_discs = 0.0;
    };

    struct CachedV2Item {
        ForwardCache fc{};
        detail::SampleLossSpec spec{};
        double d_u = 0.0;
        double d_fast = 0.0;
        double g_slope = 0.0;
        int eo16_blk = 0;
        bool is_root_for_slope = false;
    };

    struct ThreadWork {
        std::vector<double> dense_g;
        std::array<std::vector<SparseKV>, 4> fw_g;
        std::array<std::vector<SparseKV>, 4> fh_g;
        std::array<std::vector<SparseKV>, 4> rw_g;
        std::array<std::vector<SparseKV>, 4> fw_glob_g;
        std::array<std::vector<SparseKV>, 4> fw_stage_g;
        std::array<std::vector<SparseKV>, 4> rw_glob_g;
        std::array<std::vector<SparseKV>, 4> rw_stage_g;
        std::array<std::vector<SparseKV>, 4> sub_g;
        std::vector<SparseKV> theta_g_list;
        std::vector<CachedV2Item> cached_v2;
        BatchMetrics metrics{};
    };

    struct ShardReduceWork {
        std::vector<uint32_t> stamps;
        std::vector<double>   acc;
        std::vector<uint32_t> touched;
        std::vector<uint32_t> fw_touched;
        std::vector<uint32_t> rw_touched;
        uint32_t              stamp_gen = 0;
    };

    static constexpr size_t kBcCacheSize = 16384u;

    void ensure_bc_cache(float beta1, float beta2) {
        if (!inv_bc1_.empty() && cached_beta1_ == beta1 && cached_beta2_ == beta2) return;
        inv_bc1_.resize(kBcCacheSize, 1.0);
        inv_bc2_.resize(kBcCacheSize, 1.0);
        double p1 = 1.0, p2 = 1.0;
        for (size_t t = 1; t < kBcCacheSize; ++t) {
            p1 *= static_cast<double>(beta1);
            p2 *= static_cast<double>(beta2);
            inv_bc1_[t] = 1.0 / std::max(1e-12, 1.0 - p1);
            inv_bc2_[t] = 1.0 / std::max(1e-12, 1.0 - p2);
        }
        cached_beta1_ = beta1;
        cached_beta2_ = beta2;
    }

    double inv_bc1_at(uint16_t tc) const noexcept {
        const size_t idx = std::min<size_t>(tc, kBcCacheSize - 1u);
        return inv_bc1_[idx];
    }

    double inv_bc2_at(uint16_t tc) const noexcept {
        const size_t idx = std::min<size_t>(tc, kBcCacheSize - 1u);
        return inv_bc2_[idx];
    }

    void allocate() {
        const size_t n_fw = static_cast<size_t>(kNumEo16Blocks) * kFusedStates * 4u;
        const size_t n_fh = static_cast<size_t>(kNumEo16Blocks) * kFusedStates * 8u;
        const size_t n_rw = static_cast<size_t>(kNumPlies) * kRest40States;

        fused_w_.resize(n_fw);
        m_fw_.resize(n_fw);
        v_fw_.resize(n_fw);
        t_fw_.assign(n_fw, static_cast<uint16_t>(0));

        fused_h_.resize(n_fh);
        m_fh_.resize(n_fh);
        v_fh_.resize(n_fh);
        t_fh_.assign(n_fh, static_cast<uint16_t>(0));

        rest_w_.resize(n_rw);
        m_rw_.resize(n_rw);
        v_rw_.resize(n_rw);
        t_rw_.assign(n_rw, static_cast<uint16_t>(0));

        dense_.resize(kDenseParams);
        m_d_.resize(kDenseParams);
        v_d_.resize(kDenseParams);
        t_d_.assign(kDenseParams, static_cast<uint16_t>(0));

        const size_t max_sparse = std::max({n_fw, n_fh, n_rw});
        const size_t shard_cap  = (max_sparse + 3u) / 4u;
        for (int s = 0; s < 4; ++s) {
            shard_work_[static_cast<size_t>(s)].stamps.assign(shard_cap, 0u);
            shard_work_[static_cast<size_t>(s)].acc.assign(shard_cap, 0.0);
        }
    }

    void allocate_p2_hpf() {
        const size_t n_fw_g = 2u * kFusedStates;
        const size_t n_fw_s = static_cast<size_t>(kNumEo16Blocks) * kFusedStates;
        const size_t n_rw_g = 2u * kRest40States;
        const size_t n_rw_s = static_cast<size_t>(kNumEo16Blocks) * kRest40States;
        if (fw_glob_.size() == n_fw_g && fw_stage_.size() == n_fw_s &&
            rw_glob_.size() == n_rw_g && rw_stage_.size() == n_rw_s) {
            return;
        }
        fw_glob_.assign(n_fw_g, 0.0f);   m_fw_glob_.assign(n_fw_g, 0.0f);   v_fw_glob_.assign(n_fw_g, 0.0f);   t_fw_glob_.assign(n_fw_g, 0u);
        fw_stage_.assign(n_fw_s, 0.0f);  m_fw_stage_.assign(n_fw_s, 0.0f);  v_fw_stage_.assign(n_fw_s, 0.0f);  t_fw_stage_.assign(n_fw_s, 0u);
        rw_glob_.assign(n_rw_g, 0.0f);   m_rw_glob_.assign(n_rw_g, 0.0f);   v_rw_glob_.assign(n_rw_g, 0.0f);   t_rw_glob_.assign(n_rw_g, 0u);
        rw_stage_.assign(n_rw_s, 0.0f);  m_rw_stage_.assign(n_rw_s, 0.0f);  v_rw_stage_.assign(n_rw_s, 0.0f);  t_rw_stage_.assign(n_rw_s, 0u);
    }

    static inline void lazy_ema_before_update(float w_old, uint32_t& st_ref, float& ema_ref,
                                              uint64_t step_count, double log_d) noexcept {
        const uint32_t prev = static_cast<uint32_t>(step_count - 1ULL);
        const uint32_t dt   = prev - st_ref;
        if (dt > 0u) {
            const double a = std::exp(log_d * static_cast<double>(dt));
            ema_ref = static_cast<float>(a * static_cast<double>(ema_ref) + (1.0 - a) * static_cast<double>(w_old));
            st_ref  = prev;
        }
    }

    static inline void lazy_ema_after_update(float w_new, uint32_t& st_ref, float& ema_ref,
                                             uint64_t step_count, double d) noexcept {
        ema_ref = static_cast<float>(d * static_cast<double>(ema_ref) + (1.0 - d) * static_cast<double>(w_new));
        st_ref  = static_cast<uint32_t>(step_count);
    }

    void ensure_workspace(int nthreads) {
        if (static_cast<int>(work_.size()) < nthreads) {
            work_.resize(static_cast<size_t>(nthreads));
        }
        for (int t = 0; t < nthreads; ++t) {
            work_[static_cast<size_t>(t)].dense_g.resize(kDenseParams);
        }
    }

    void ensure_pair_workspace(int nthreads) {
        if (static_cast<int>(pair_work_.size()) < nthreads) {
            pair_work_.resize(static_cast<size_t>(nthreads));
        }
        for (int t = 0; t < nthreads; ++t) {
            pair_work_[static_cast<size_t>(t)].dense_g.resize(kDenseParams);
        }
    }

    void allocate_spatial_sub() {
        if (sub_w_.size() == kSubTotal) return;
        sub_w_.assign(kSubTotal, 0.0f);
        m_sub_.assign(kSubTotal, 0.0f);
        v_sub_.assign(kSubTotal, 0.0f);
        t_sub_.assign(kSubTotal, static_cast<uint16_t>(0));
    }

    double alpha_for_ply(int ply, const TrainConfig& cfg, bool& out_saturated) const noexcept {
        if (!cfg.learn_rank_alpha) {
            out_saturated = false;
            return 1.0;
        }
        const int ply_c = std::clamp(ply, 0, kNumPlies - 1);
        const int blk   = (ply_c / 8) * 2 + (ply_c & 1);
        const float th  = theta_rank_[static_cast<size_t>(blk)];
        out_saturated   = false;
        return std::exp(std::clamp(static_cast<double>(th), -1.0, 1.0));
    }

    static void compute_slope_reg_on_span(CachedV2Item* items, size_t n,
                                          const TrainConfig& cfg, bool write_grads,
                                          double& out_loss, double& out_slope) noexcept {
        out_loss  = 0.0;
        out_slope = 1.0;
        if (cfg.slope_reg_lambda <= 0.0f || n == 0u) return;

        double sum_v = 0.0, sum_y = 0.0;
        size_t nr = 0u;
        for (size_t i = 0; i < n; ++i) {
            if (!items[i].is_root_for_slope) continue;
            sum_v += items[i].fc.pred_discs;
            sum_y += items[i].spec.target;
            ++nr;
        }
        if (nr < 32u) return;

        const double nrd   = static_cast<double>(nr);
        const double v_bar = sum_v / nrd;
        const double y_bar = sum_y / nrd;
        double sum_c = 0.0, sum_v2 = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (!items[i].is_root_for_slope) continue;
            const double dv = items[i].fc.pred_discs - v_bar;
            const double dy = items[i].spec.target - y_bar;
            sum_c  += dv * dy;
            sum_v2 += dv * dv;
        }
        const double C   = sum_c / nrd;
        const double V   = sum_v2 / nrd;
        const double D   = V + static_cast<double>(cfg.slope_reg_eps);
        const double S   = C / D;
        const double lam = static_cast<double>(cfg.slope_reg_lambda);
        out_loss  = lam * (S - 1.0) * (S - 1.0);
        out_slope = S;

        if (write_grads) {
            const double coeff = (2.0 * lam * (S - 1.0)) / (nrd * D);
            for (size_t i = 0; i < n; ++i) {
                if (!items[i].is_root_for_slope) continue;
                items[i].g_slope = coeff * ((items[i].spec.target - y_bar) - 2.0 * S * (items[i].fc.pred_discs - v_bar));
            }
        }
    }

    void compute_slope_reg_barrier(int active_threads, const TrainConfig& cfg,
                                   double& out_loss, double& out_slope) noexcept {
        out_loss  = 0.0;
        out_slope = 1.0;
        double sum_v = 0.0, sum_y = 0.0;
        size_t nr = 0u;
        for (int t = 0; t < active_threads; ++t) {
            for (const auto& item : work_[static_cast<size_t>(t)].cached_v2) {
                if (!item.is_root_for_slope) continue;
                sum_v += item.fc.pred_discs;
                sum_y += item.spec.target;
                ++nr;
            }
        }
        if (nr < 32u) return;

        const double nrd   = static_cast<double>(nr);
        const double v_bar = sum_v / nrd;
        const double y_bar = sum_y / nrd;
        double sum_c = 0.0, sum_v2 = 0.0;
        for (int t = 0; t < active_threads; ++t) {
            for (const auto& item : work_[static_cast<size_t>(t)].cached_v2) {
                if (!item.is_root_for_slope) continue;
                const double dv = item.fc.pred_discs - v_bar;
                const double dy = item.spec.target - y_bar;
                sum_c  += dv * dy;
                sum_v2 += dv * dv;
            }
        }
        const double C   = sum_c / nrd;
        const double V   = sum_v2 / nrd;
        const double D   = V + static_cast<double>(cfg.slope_reg_eps);
        const double S   = C / D;
        const double lam = static_cast<double>(cfg.slope_reg_lambda);
        out_loss  = lam * (S - 1.0) * (S - 1.0);
        out_slope = S;

        const double coeff = (2.0 * lam * (S - 1.0)) / (nrd * D);
        for (int t = 0; t < active_threads; ++t) {
            for (auto& item : work_[static_cast<size_t>(t)].cached_v2) {
                if (!item.is_root_for_slope) continue;
                item.g_slope = coeff * ((item.spec.target - y_bar) - 2.0 * S * (item.fc.pred_discs - v_bar));
            }
        }
    }

    FullGrad flatten_thread_work(ThreadWork& tw) const {
        FullGrad fg{};
        fg.fused_w.assign(fused_w_.size(), 0.0);
        fg.fused_h.assign(fused_h_.size(), 0.0);
        fg.rest_w.assign(rest_w_.size(), 0.0);
        fg.dense = std::move(tw.dense_g);
        fg.theta_rank.fill(0.0);
        if (p2_hpf_enabled_) {
            fg.fw_glob.assign(fw_glob_.size(),   0.0);
            fg.fw_stage.assign(fw_stage_.size(), 0.0);
            fg.rw_glob.assign(rw_glob_.size(),   0.0);
            fg.rw_stage.assign(rw_stage_.size(), 0.0);
        }
        if (spatial_sub_enabled_) {
            fg.sub_w.assign(sub_w_.size(), 0.0);
        }
        for (const auto& kv : tw.theta_g_list) {
            if (kv.idx < kNumEo16Blocks) fg.theta_rank[kv.idx] += kv.val;
        }
        for (int s = 0; s < 4; ++s) {
            for (const auto& kv : tw.fw_g[s]) fg.fused_w[kv.idx] += kv.val;
            for (const auto& kv : tw.fh_g[s]) fg.fused_h[kv.idx] += kv.val;
            for (const auto& kv : tw.rw_g[s]) fg.rest_w[kv.idx]  += kv.val;
            if (p2_hpf_enabled_) {
                for (const auto& kv : tw.fw_glob_g[s])  fg.fw_glob[kv.idx]  += kv.val;
                for (const auto& kv : tw.fw_stage_g[s]) fg.fw_stage[kv.idx] += kv.val;
                for (const auto& kv : tw.rw_glob_g[s])  fg.rw_glob[kv.idx]  += kv.val;
                for (const auto& kv : tw.rw_stage_g[s]) fg.rw_stage[kv.idx] += kv.val;
            }
            if (spatial_sub_enabled_) {
                for (const auto& kv : tw.sub_g[s]) fg.sub_w[kv.idx] += kv.val;
            }
        }
        return fg;
    }

    void apply_dense_adamw(size_t idx, float g, const TrainConfig& cfg,
                           bool ema_on, double ema_d, double ema_log_d) noexcept {
        if (g == 0.0f) return;

        float lr_scale = 1.0f;
        float clip_mag = 127.0f;
        if (idx < kOffBeta) {
            lr_scale = 16.0f;
            clip_mag = 8192.0f;
        } else if (idx < kOffW1) {
            lr_scale = 4.0f;
            clip_mag = 1023.0f;
        } else if (idx < kOffB1) {
            lr_scale = 1.0f;
            clip_mag = 127.0f;
        } else if (idx < kOffW2) {
            lr_scale = 8.0f;
            clip_mag = 8192.0f;
        } else if (idx < kOffB2) {
            lr_scale = 1.0f;
            clip_mag = 127.0f;
        } else {
            lr_scale = 8.0f;
            clip_mag = 8192.0f;
        }

        const bool apply_wd = (idx >= kOffW1 && idx < kOffB1) || (idx >= kOffW2 && idx < kOffB2);
        const double wd = apply_wd ? static_cast<double>(cfg.weight_decay) : 0.0;

        const double lr_eff = static_cast<double>(cfg.lr) * static_cast<double>(lr_scale);
        const float w_old = dense_[idx];
        double w = static_cast<double>(w_old);

        if (ema_on) lazy_ema_before_update(w_old, ema_st_d_[idx], ema_d_[idx], step_count_, ema_log_d);
        if (t_d_[idx] < 65535u) ++t_d_[idx];
        const uint16_t tc = t_d_[idx];
        const double m = static_cast<double>(cfg.beta1) * m_d_[idx] + (1.0 - cfg.beta1) * g;
        const double v = static_cast<double>(cfg.beta2) * v_d_[idx] + (1.0 - cfg.beta2) * g * g;
        m_d_[idx] = static_cast<float>(m);
        v_d_[idx] = static_cast<float>(v);

        const double mhat = m * inv_bc1_at(tc);
        const double vhat = v * inv_bc2_at(tc);
        const double damp = (cfg.count_damp_n0 > 0.0f)
            ? std::min(1.0, std::sqrt(static_cast<double>(tc) / static_cast<double>(cfg.count_damp_n0)))
            : 1.0;
        w -= lr_eff * (damp * (mhat / (std::sqrt(vhat) + cfg.eps)) + wd * w);
        const float w_new = std::clamp(static_cast<float>(w), -clip_mag, clip_mag);
        dense_[idx] = w_new;
        if (ema_on) lazy_ema_after_update(w_new, ema_st_d_[idx], ema_d_[idx], step_count_, ema_d);
    }

    ForwardOut forward_with_cache(uint64_t P, uint64_t O, int ply, bool qat,
                                    ForwardCache& fc, bool use_ema = false,
                                    float eb_kf = 0.0f, float eb_ks = 0.0f) const noexcept {
        const auto& tbl  = EvalT::tables();
        const auto& cmap = canon_map();

        const bool ema_on = use_ema && ema_initialized_;
        const float* fw_p = ema_on ? ema_fw_.data() : fused_w_.data();
        const float* fh_p = ema_on ? ema_fh_.data() : fused_h_.data();
        const float* rw_p = ema_on ? ema_rw_.data() : rest_w_.data();
        const float* dn_p = ema_on ? ema_d_.data()  : dense_.data();
        const float* fw_g_p = p2_hpf_enabled_ ? (ema_on ? ema_fw_glob_.data()  : fw_glob_.data())  : nullptr;
        const float* fw_s_p = p2_hpf_enabled_ ? (ema_on ? ema_fw_stage_.data() : fw_stage_.data()) : nullptr;
        const float* rw_g_p = p2_hpf_enabled_ ? (ema_on ? ema_rw_glob_.data()  : rw_glob_.data())  : nullptr;
        const float* rw_s_p = p2_hpf_enabled_ ? (ema_on ? ema_rw_stage_.data() : rw_stage_.data()) : nullptr;
        const float* sub_p  = spatial_sub_enabled_ ? (ema_on ? ema_sub_w_.data() : sub_w_.data()) : nullptr;
        const bool   do_eb  = (eb_kf > 0.0f || eb_ks > 0.0f);

        uint8_t trit[64];
        for (int sq = 0; sq < 64; ++sq) {
            const uint64_t bit = 1ULL << sq;
            trit[sq] = (O & bit) ? 2u : ((P & bit) ? 0u : 1u);
        }

        fc.ply_c    = std::clamp(ply, 0, kNumPlies - 1);
        fc.eo16_blk = (fc.ply_c / 8) * 2 + (fc.ply_c & 1);
        fc.sub      = (fc.ply_c / 2) & 3;

        const size_t fused_base = static_cast<size_t>(fc.eo16_blk) * kFusedStates;
        const size_t rest_base  = static_cast<size_t>(fc.ply_c) * kRest40States;
        const size_t par        = static_cast<size_t>(fc.ply_c & 1);

        double lin_sum = static_cast<double>(
            detail::qat_round_clamp(dn_p[kOffLinearBias + fc.ply_c], -8192.0f, 8192.0f, qat)
        );
        double g[4][8]{};

        for (int p = 0; p < kNumFused; ++p) {
            const auto& ps = tbl.pats[p];
            uint32_t idx = 0, mul = 1;
            for (int i = 0; i < ps.num_cells; ++i) {
                idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                mul *= 3u;
            }
            const uint32_t cidx = cmap.to_canon[ps.type_id][idx];
            const uint32_t rel_slot = ps.table_offset + cidx;
            fc.fused_rel[p]   = rel_slot;
            fc.fused_canon[p] = static_cast<uint32_t>(fused_base + rel_slot);

            const size_t fw_idx = static_cast<size_t>(fc.fused_canon[p]) * 4u + static_cast<size_t>(fc.sub);
            const float w_fine = fw_p[fw_idx];
            double sum_w = static_cast<double>(w_fine);
            if (do_eb && eb_kf > 0.0f) {
                const double nf = static_cast<double>(eb_count_fw(fw_idx));
                sum_w *= (nf / (nf + static_cast<double>(eb_kf)));
            }
            if (p2_hpf_enabled_) {
                const size_t s_idx = static_cast<size_t>(fc.eo16_blk) * kFusedStates + rel_slot;
                double w_stage = static_cast<double>(fw_s_p[s_idx]);
                if (do_eb && eb_ks > 0.0f) {
                    const double ns = static_cast<double>(eb_count_fw_stage(s_idx));
                    w_stage *= (ns / (ns + static_cast<double>(eb_ks)));
                }
                sum_w += static_cast<double>(fw_g_p[par * kFusedStates + rel_slot]) + w_stage;
            }
            if (spatial_sub_enabled_) {
                const int32_t sub_local = cmap.fused_rel_to_sub[rel_slot];
                if (sub_local >= 0) {
                    const int32_t sub_slot = static_cast<int32_t>(static_cast<size_t>(fc.eo16_blk) * kSubStates) + sub_local;
                    fc.pat_sub_idx[p] = sub_slot;
                    sum_w += static_cast<double>(sub_p[sub_slot]);
                } else {
                    fc.pat_sub_idx[p] = -1;
                }
            }
            const float raw_w = static_cast<float>(sum_w);
            const float wval = detail::qat_round_clamp(raw_w, -2047.0f, 2047.0f, qat);
            lin_sum += static_cast<double>(wval);

            if (use_nonlinear_) {
                const size_t h_off = static_cast<size_t>(fc.fused_canon[p]) * 8u;
                for (int k = 0; k < 8; ++k) {
                    const float hv = detail::qat_round_clamp(fh_p[h_off + k], -127.0f, 127.0f, qat);
                    if (p < kNumKey14) {
                        g[2][k] += hv;
                        if (p < 4) g[0][k] += hv;
                        else if (p == 8 || p == 9) g[1][k] += hv;
                    } else {
                        g[3][k] += hv;
                    }
                }
            }
        }

        const double fused_lin_sum = lin_sum;
        fc.fast_discs = qat
            ? (std::clamp(detail::qat_floor_only(fused_lin_sum / 16.0, true), -8192.0, 8192.0) / 128.0)
            : (fused_lin_sum / 2048.0);

        for (int p = kNumFused; p < kNumPatterns; ++p) {
            const auto& ps = tbl.pats[p];
            uint32_t idx = 0, mul = 1;
            for (int i = 0; i < ps.num_cells; ++i) {
                idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                mul *= 3u;
            }
            const uint32_t cidx = cmap.to_canon[ps.type_id][idx];
            const uint32_t rel_slot = ps.table_offset + cidx;
            const uint32_t slot = static_cast<uint32_t>(rest_base + rel_slot);
            fc.rest_rel[p - kNumFused]   = rel_slot;
            fc.rest_canon[p - kNumFused] = slot;

            const float w_fine = rw_p[slot];
            double sum_w = static_cast<double>(w_fine);
            if (do_eb && eb_kf > 0.0f) {
                const double nf = static_cast<double>(eb_count_rw(slot));
                sum_w *= (nf / (nf + static_cast<double>(eb_kf)));
            }
            if (p2_hpf_enabled_) {
                const size_t s_idx = static_cast<size_t>(fc.eo16_blk) * kRest40States + rel_slot;
                double w_stage = static_cast<double>(rw_s_p[s_idx]);
                if (do_eb && eb_ks > 0.0f) {
                    const double ns = static_cast<double>(eb_count_rw_stage(s_idx));
                    w_stage *= (ns / (ns + static_cast<double>(eb_ks)));
                }
                sum_w += static_cast<double>(rw_g_p[par * kRest40States + rel_slot]) + w_stage;
            }
            if (spatial_sub_enabled_) {
                const int32_t sub_local = cmap.rest_rel_to_sub[rel_slot];
                if (sub_local >= 0) {
                    const int32_t sub_slot = static_cast<int32_t>(static_cast<size_t>(fc.eo16_blk) * kSubStates) + sub_local;
                    fc.pat_sub_idx[p] = sub_slot;
                    sum_w += static_cast<double>(sub_p[sub_slot]);
                } else {
                    fc.pat_sub_idx[p] = -1;
                }
            }
            const float raw_w = static_cast<float>(sum_w);
            lin_sum += static_cast<double>(detail::qat_round_clamp(raw_w, -2047.0f, 2047.0f, qat));
        }

        if (!use_nonlinear_) {
            if (qat) {
                const double sc_units = detail::qat_shift_clamp(
                    lin_sum / 16.0, -static_cast<double>(SCORE_MAX), static_cast<double>(SCORE_MAX), true
                );
                fc.pred_discs = sc_units / 128.0;
            } else {
                fc.pred_discs = lin_sum / 2048.0;
            }
            fc.u_sigma    = 0.0;
            return ForwardOut{fc.pred_discs, 0.0, fc.fast_discs};
        }

        constexpr double g_inv_shift[4] = {1.0 / 4.0, 1.0 / 2.0, 1.0 / 16.0, 1.0 / 8.0};
        for (int grp = 0; grp < 4; ++grp) {
            for (int k = 0; k < 8; ++k) {
                const double raw = g[grp][k] * g_inv_shift[grp];
                fc.a_active[grp][k] = (raw > 0.0 && raw < 127.0);
                fc.a[grp][k] = detail::qat_shift_clamp(raw, 0.0, 127.0, qat);
            }
        }

        for (int k = 0; k < 8; ++k) {
            fc.terms[0 + k]  = detail::qat_floor_only((fc.a[0][k] * fc.a[0][k]) / 128.0, qat);
            fc.terms[8 + k]  = detail::qat_floor_only((fc.a[1][k] * fc.a[1][k]) / 128.0, qat);
            fc.terms[16 + k] = detail::qat_floor_only((fc.a[2][k] * fc.a[2][k]) / 128.0, qat);
            fc.terms[24 + k] = detail::qat_floor_only((fc.a[3][k] * fc.a[3][k]) / 128.0, qat);
            fc.terms[32 + k] = detail::qat_floor_only((fc.a[0][k] * fc.a[1][k]) / 128.0, qat);
            fc.terms[40 + k] = detail::qat_floor_only((fc.a[2][k] * fc.a[3][k]) / 128.0, qat);
        }

        double cross_sum = 0.0;
        const size_t beta_off = kOffBeta + static_cast<size_t>(fc.ply_c) * 48u;
        for (int k = 0; k < 48; ++k) {
            const float bv = detail::qat_round_clamp(dn_p[beta_off + k], -1023.0f, 1023.0f, qat);
            cross_sum += fc.terms[k] * static_cast<double>(bv);
        }

        int8_t mob[16];
        eval::extract_mobility_features_16_neon(P, O, mob);
        for (int i = 0; i < 16; ++i) fc.mlp_in[i] = static_cast<double>(mob[i]);
        for (int k = 0; k < 8; ++k) {
            fc.mlp_in[16 + k] = detail::qat_floor_only(0.5 * (fc.terms[0 + k] + fc.terms[8 + k]), qat);
            fc.mlp_in[24 + k] = detail::qat_floor_only(0.5 * (fc.terms[16 + k] + fc.terms[24 + k]), qat);
        }

        const size_t w1_off = kOffW1 + static_cast<size_t>(fc.ply_c) * 512u;
        const size_t b1_off = kOffB1 + static_cast<size_t>(fc.ply_c) * 16u;
        for (int j = 0; j < 16; ++j) {
            double acc = static_cast<double>(
                detail::qat_round_clamp(dn_p[b1_off + j], -8192.0f, 8192.0f, qat)
            );
            for (int i = 0; i < 32; ++i) {
                const float wv = detail::qat_round_clamp(
                    dn_p[w1_off + eval::sdot_weight_offset(32, j, i)], -127.0f, 127.0f, qat
                );
                acc += static_cast<double>(wv) * fc.mlp_in[i];
            }
            const double scaled = acc / 128.0;
            fc.u1_active[j] = (scaled > 0.0 && scaled < 127.0);
            fc.u1[j]        = detail::qat_shift_clamp(scaled, 0.0, 127.0, qat);
            fc.h1_act[j]    = detail::qat_floor_only((fc.u1[j] * fc.u1[j]) / 128.0, qat);
        }

        const size_t w2_off = kOffW2 + static_cast<size_t>(fc.ply_c) * 64u;
        const size_t b2_off = kOffB2 + static_cast<size_t>(fc.ply_c) * 4u;
        double h2_out[2]{};
        for (int o = 0; o < 2; ++o) {
            double acc = static_cast<double>(
                detail::qat_round_clamp(dn_p[b2_off + o], -8192.0f, 8192.0f, qat)
            );
            for (int j = 0; j < 16; ++j) {
                const float wv = detail::qat_round_clamp(
                    dn_p[w2_off + eval::sdot_weight_offset(16, o, j)], -127.0f, 127.0f, qat
                );
                acc += static_cast<double>(wv) * static_cast<double>(fc.h1_act[j]);
            }
            h2_out[o] = acc;
        }

        if (qat) {
            const double total_sc = detail::qat_floor_only(lin_sum / 16.0, true)
                                  + detail::qat_floor_only(cross_sum / 128.0, true)
                                  + detail::qat_floor_only(h2_out[0] / 64.0, true);
            fc.pred_discs = std::clamp(total_sc, -static_cast<double>(SCORE_MAX), static_cast<double>(SCORE_MAX)) / 128.0;
        } else {
            fc.pred_discs = lin_sum / 2048.0 + cross_sum / 16384.0 + h2_out[0] / 8192.0;
        }
        fc.u_sigma    = h2_out[1];
        return ForwardOut{fc.pred_discs, fc.u_sigma, fc.fast_discs};
    }

    void backward_from_cache(const ForwardCache& fc, double d_pred, double d_u_sig,
                             const TrainConfig& cfg, ThreadWork& tw,
                             double d_fast_pred = 0.0) const noexcept {
        // Linear path gradients (d_fast_pred applies ONLY to linear_bias + fused 24 linear terms)
        const double d_lin_fused = (d_pred + d_fast_pred) / 2048.0;
        const double d_lin_rest  = d_pred / 2048.0;
        tw.dense_g[kOffLinearBias + fc.ply_c] += d_lin_fused;

        const uint32_t par = static_cast<uint32_t>(fc.ply_c & 1);
        for (int p = 0; p < kNumFused; ++p) {
            const uint32_t raw_idx = fc.fused_canon[p] * 4u + static_cast<uint32_t>(fc.sub);
            tw.fw_g[raw_idx & 3u].push_back(SparseKV{raw_idx, d_lin_fused});
            if (p2_hpf_enabled_) {
                const uint32_t g_idx = par * static_cast<uint32_t>(kFusedStates) + fc.fused_rel[p];
                const uint32_t s_idx = static_cast<uint32_t>(fc.eo16_blk) * static_cast<uint32_t>(kFusedStates) + fc.fused_rel[p];
                tw.fw_glob_g[g_idx & 3u].push_back(SparseKV{g_idx, d_lin_fused});
                tw.fw_stage_g[s_idx & 3u].push_back(SparseKV{s_idx, d_lin_fused});
            }
        }
        for (int p = kNumFused; p < kNumPatterns; ++p) {
            const uint32_t raw_idx = fc.rest_canon[p - kNumFused];
            tw.rw_g[raw_idx & 3u].push_back(SparseKV{raw_idx, d_lin_rest});
            if (p2_hpf_enabled_) {
                const uint32_t rel   = fc.rest_rel[p - kNumFused];
                const uint32_t g_idx = par * static_cast<uint32_t>(kRest40States) + rel;
                const uint32_t s_idx = static_cast<uint32_t>(fc.eo16_blk) * static_cast<uint32_t>(kRest40States) + rel;
                tw.rw_glob_g[g_idx & 3u].push_back(SparseKV{g_idx, d_lin_rest});
                tw.rw_stage_g[s_idx & 3u].push_back(SparseKV{s_idx, d_lin_rest});
            }
        }
        if (spatial_sub_enabled_) {
            for (int p = 0; p < kNumPatterns; ++p) {
                const int32_t sidx = fc.pat_sub_idx[p];
                if (sidx >= 0) {
                    const uint32_t uidx = static_cast<uint32_t>(sidx);
                    const double gval = (p < kNumFused) ? d_lin_fused : d_lin_rest;
                    tw.sub_g[uidx & 3u].push_back(SparseKV{uidx, gval});
                }
            }
        }

        if (!use_nonlinear_) return;

        // Layer 2 (16 -> 2)
        const double d_h2_0 = d_pred / 8192.0;
        const double d_h2_1 = d_u_sig;
        const size_t w2_off = kOffW2 + static_cast<size_t>(fc.ply_c) * 64u;
        const size_t b2_off = kOffB2 + static_cast<size_t>(fc.ply_c) * 4u;

        tw.dense_g[b2_off + 0] += d_h2_0;
        tw.dense_g[b2_off + 1] += d_h2_1;

        double d_h1_act[16]{};
        const double trunk_d_u = d_h2_1 * static_cast<double>(cfg.sigma_trunk_grad_scale);
        for (int j = 0; j < 16; ++j) {
            const size_t idx0 = w2_off + eval::sdot_weight_offset(16, 0, j);
            const size_t idx1 = w2_off + eval::sdot_weight_offset(16, 1, j);
            const float w0 = detail::qat_round_clamp(dense_[idx0], -127.0f, 127.0f, cfg.qat_enabled);
            const float w1 = detail::qat_round_clamp(dense_[idx1], -127.0f, 127.0f, cfg.qat_enabled);
            tw.dense_g[idx0] += d_h2_0 * static_cast<double>(fc.h1_act[j]);
            tw.dense_g[idx1] += d_h2_1 * static_cast<double>(fc.h1_act[j]);
            d_h1_act[j] = d_h2_0 * static_cast<double>(w0) + trunk_d_u * static_cast<double>(w1);
        }

        // Layer 1 SCReLU + (32 -> 16)
        const size_t w1_off = kOffW1 + static_cast<size_t>(fc.ply_c) * 512u;
        const size_t b1_off = kOffB1 + static_cast<size_t>(fc.ply_c) * 16u;
        double d_mlp_in[32]{};
        for (int j = 0; j < 16; ++j) {
            if (!fc.u1_active[j]) continue;
            const double d_h1 = d_h1_act[j] * (2.0 * static_cast<double>(fc.u1[j]) / 128.0) / 128.0;
            tw.dense_g[b1_off + j] += d_h1;
            for (int i = 0; i < 32; ++i) {
                const size_t widx = w1_off + eval::sdot_weight_offset(32, j, i);
                const float wv = detail::qat_round_clamp(dense_[widx], -127.0f, 127.0f, cfg.qat_enabled);
                tw.dense_g[widx] += d_h1 * static_cast<double>(fc.mlp_in[i]);
                d_mlp_in[i] += d_h1 * static_cast<double>(wv);
            }
        }

        // Crosses + Pooled SCReLU terms
        double d_terms[48]{};
        const double d_cross = d_pred / 16384.0;
        const size_t beta_off = kOffBeta + static_cast<size_t>(fc.ply_c) * 48u;
        for (int k = 0; k < 48; ++k) {
            const float bv = detail::qat_round_clamp(dense_[beta_off + k], -1023.0f, 1023.0f, cfg.qat_enabled);
            tw.dense_g[beta_off + k] += d_cross * static_cast<double>(fc.terms[k]);
            d_terms[k] = d_cross * static_cast<double>(bv);
        }
        for (int k = 0; k < 8; ++k) {
            d_terms[0 + k]  += 0.5 * d_mlp_in[16 + k];
            d_terms[8 + k]  += 0.5 * d_mlp_in[16 + k];
            d_terms[16 + k] += 0.5 * d_mlp_in[24 + k];
            d_terms[24 + k] += 0.5 * d_mlp_in[24 + k];
        }

        double d_g[4][8]{};
        constexpr double g_inv_shift[4] = {1.0 / 4.0, 1.0 / 2.0, 1.0 / 16.0, 1.0 / 8.0};
        for (int k = 0; k < 8; ++k) {
            const double da0 = (2.0 * fc.a[0][k] / 128.0) * d_terms[0 + k]
                             + (fc.a[1][k] / 128.0) * d_terms[32 + k];
            const double da1 = (2.0 * fc.a[1][k] / 128.0) * d_terms[8 + k]
                             + (fc.a[0][k] / 128.0) * d_terms[32 + k];
            const double da2 = (2.0 * fc.a[2][k] / 128.0) * d_terms[16 + k]
                             + (fc.a[3][k] / 128.0) * d_terms[40 + k];
            const double da3 = (2.0 * fc.a[3][k] / 128.0) * d_terms[24 + k]
                             + (fc.a[2][k] / 128.0) * d_terms[40 + k];

            if (fc.a_active[0][k]) d_g[0][k] = da0 * g_inv_shift[0];
            if (fc.a_active[1][k]) d_g[1][k] = da1 * g_inv_shift[1];
            if (fc.a_active[2][k]) d_g[2][k] = da2 * g_inv_shift[2];
            if (fc.a_active[3][k]) d_g[3][k] = da3 * g_inv_shift[3];
        }

        for (int p = 0; p < kNumFused; ++p) {
            const uint32_t base_h = fc.fused_canon[p] * 8u;
            for (int k = 0; k < 8; ++k) {
                double gh = 0.0;
                if (p < kNumKey14) {
                    gh += d_g[2][k];
                    if (p < 4) gh += d_g[0][k];
                    else if (p == 8 || p == 9) gh += d_g[1][k];
                } else {
                    gh += d_g[3][k];
                }
                if (gh != 0.0) {
                    const uint32_t hidx = base_h + static_cast<uint32_t>(k);
                    tw.fh_g[hidx & 3u].push_back(SparseKV{hidx, gh});
                }
            }
        }
    }

    void accumulate_sample_grad(const TrainBatchItem& item, const TrainConfig& cfg,
                                double inv_b, ThreadWork& tw) const noexcept {
        ForwardCache fc{};
        const auto fo = forward_with_cache(item.sample.P, item.sample.O, item.sample.ply,
                                           cfg.qat_enabled, fc);

        const auto spec = detail::eval_value_loss_and_grad(item.sample, fo.pred_discs, fo.u_sigma, cfg);
        double d_u = 0.0;
        const double l_sig = spec.use_sigma
            ? detail::sigma_nll_loss_and_grad(fo.u_sigma, fo.pred_discs, spec.target, cfg.sigma_loss_weight, d_u)
            : 0.0;

        double l_bell = 0.0;
        double d_bell_cur = 0.0;
        ForwardCache fc_nxt{};
        double d_bell_nxt = 0.0;
        bool backprop_nxt = false;

        if (spec.use_bellman && cfg.bellman_weight > 0.0f && item.has_next) {
            const auto fo_nxt = forward_with_cache(item.next_sample.P, item.next_sample.O,
                                                   item.next_sample.ply, cfg.qat_enabled, fc_nxt);
            const double sign = ((item.next_sample.flags & FLAG_AFTER_PASS) != 0u) ? 1.0 : -1.0;
            double d_diff = 0.0;
            l_bell = static_cast<double>(cfg.bellman_weight) *
                     detail::huber_loss_and_grad(fo.pred_discs, sign * fo_nxt.pred_discs,
                                                 cfg.huber_delta, d_diff);
            d_bell_cur = static_cast<double>(cfg.bellman_weight) * d_diff;
            d_bell_nxt = -sign * d_bell_cur;
            backprop_nxt = true;
        }

        tw.metrics.value_loss   += spec.l_val * inv_b;
        tw.metrics.sigma_loss   += l_sig * inv_b;
        tw.metrics.bellman_loss += l_bell * inv_b;
        tw.metrics.total_loss   += (spec.l_val + l_sig + l_bell) * inv_b;
        tw.metrics.rmse_discs   += spec.err * spec.err;
        tw.metrics.mae_discs    += std::abs(spec.err);
        if ((item.sample.flags & FLAG_TREESTRAP_NODE) == 0u) {
            tw.metrics.root_rmse_discs += spec.err * spec.err;
            ++tw.metrics.root_count;
        } else {
            ++tw.metrics.ts_count;
            if (spec.d_pred != 0.0) ++tw.metrics.ts_viol_count;
        }

        const double total_d_pred = spec.d_pred + d_bell_cur;
        if (total_d_pred != 0.0 || d_u != 0.0) {
            backward_from_cache(fc, total_d_pred * inv_b, d_u * inv_b, cfg, tw);
        }
        if (backprop_nxt && d_bell_nxt != 0.0) {
            backward_from_cache(fc_nxt, d_bell_nxt * inv_b, 0.0, cfg, tw);
        }
    }

    void forward_sample_v2_cached(const TrainBatchItemV2& item, const TrainConfig& cfg,
                                  double inv_b, CachedV2Item& out, BatchMetrics& bm) const noexcept {
        const auto fo = forward_with_cache(item.sample.P, item.sample.O, item.sample.ply,
                                           cfg.qat_enabled, out.fc);
        bool sat = false;
        const double alpha = alpha_for_ply(item.sample.ply, cfg, sat);
        out.spec = detail::eval_value_loss_and_grad_v2(
            item.sample, fo.pred_discs, fo.u_sigma, cfg, alpha, sat
        );
        out.d_u = 0.0;
        const double sig_w = static_cast<double>(cfg.sigma_loss_weight)
                           * (static_cast<double>(item.sample.weight_q8) / 256.0);
        const double l_sig = out.spec.use_sigma
            ? detail::sigma_nll_loss_and_grad(fo.u_sigma, fo.pred_discs, out.spec.target, sig_w, out.d_u)
            : 0.0;
        out.d_fast = 0.0;
        const double l_fast = detail::eval_fast_loss_and_grad_v2(
            item.sample, fo.fast_discs, out.spec.target, cfg, out.d_fast
        );
        out.g_slope = 0.0;
        out.eo16_blk = out.fc.eo16_blk;
        out.is_root_for_slope = ((item.sample.flags & S32_IS_LEAF_RESEARCH) == 0u && item.sample.weight_q8 > 0u);

        bm.value_loss += out.spec.l_val * inv_b;
        bm.sigma_loss += l_sig * inv_b;
        bm.fast_loss  += l_fast * inv_b;
        bm.total_loss += (out.spec.l_val + l_sig + l_fast) * inv_b;
        bm.rmse_discs += out.spec.err * out.spec.err;
        bm.mae_discs  += std::abs(out.spec.err);
        if ((item.sample.flags & S32_IS_LEAF_RESEARCH) != 0u) {
            bm.leaf_rmse_discs += out.spec.err * out.spec.err;
            ++bm.leaf_count;
        } else {
            bm.root_rmse_discs += out.spec.err * out.spec.err;
            ++bm.root_count;
        }
    }

    void accumulate_sample_grad_v2(const TrainBatchItemV2& item, const TrainConfig& cfg,
                                   double inv_b, ThreadWork& tw) const noexcept {
        CachedV2Item ci{};
        forward_sample_v2_cached(item, cfg, inv_b, ci, tw.metrics);

        if (cfg.learn_rank_alpha && ci.spec.d_theta != 0.0) {
            tw.theta_g_list.push_back(SparseKV{static_cast<uint32_t>(ci.eo16_blk), ci.spec.d_theta * inv_b});
        }
        if (ci.spec.d_pred != 0.0 || ci.d_u != 0.0 || ci.d_fast != 0.0) {
            backward_from_cache(ci.fc, ci.spec.d_pred * inv_b, ci.d_u * inv_b, cfg, tw, ci.d_fast * inv_b);
        }
    }

    void accumulate_pair_grad(const Sample32Pair& pr, const TrainConfig& cfg,
                              double inv_p, ThreadWork& tw) const noexcept {
        ForwardCache fc1{}, fc2{};
        const auto fo1 = forward_with_cache(pr.first.P,  pr.first.O,  pr.first.ply,
                                            cfg.qat_enabled, fc1);
        const auto fo2 = forward_with_cache(pr.second.P, pr.second.O, pr.second.ply,
                                            cfg.qat_enabled, fc2);
        bool sat = false;
        const double alpha = alpha_for_ply(pr.first.ply, cfg, sat);
        const auto ps = detail::eval_pair_rank_loss_and_grad(
            pr.first, pr.second, fo1.pred_discs, fo2.pred_discs, cfg, alpha, sat
        );
        if (!ps.valid) return;

        tw.metrics.pair_loss  += ps.loss * inv_p;
        tw.metrics.total_loss += ps.loss * inv_p;
        ++tw.metrics.pair_count;
        if (ps.correct) tw.metrics.pair_rank_acc += 1.0;

        if (cfg.learn_rank_alpha && ps.d_theta != 0.0) {
            tw.theta_g_list.push_back(SparseKV{static_cast<uint32_t>(fc1.eo16_blk), ps.d_theta * inv_p});
        }
        if (ps.dv1 != 0.0) {
            backward_from_cache(fc1, ps.dv1 * inv_p, 0.0, cfg, tw);
        }
        if (ps.dv2 != 0.0) {
            backward_from_cache(fc2, ps.dv2 * inv_p, 0.0, cfg, tw);
        }
    }

    template <typename BatchT, typename AccumFn>
    BatchMetrics run_batch_step(const std::vector<BatchT>& batch, const TrainConfig& cfg, AccumFn&& accum_fn) {
        BatchMetrics metrics{};
        if (batch.empty()) return metrics;

        const int nthreads = std::max(1, cfg.num_threads);
        const size_t B = batch.size();
        const int active_threads = std::min<int>(nthreads, static_cast<int>(B));

        ensure_workspace(active_threads);

        auto compute_chunk = [&](int tid) {
            const size_t beg = (B * static_cast<size_t>(tid)) / static_cast<size_t>(active_threads);
            const size_t end = (B * static_cast<size_t>(tid + 1)) / static_cast<size_t>(active_threads);

            auto& tw = work_[static_cast<size_t>(tid)];
            std::fill(tw.dense_g.begin(), tw.dense_g.end(), 0.0);
            tw.theta_g_list.clear();
            for (int s = 0; s < 4; ++s) {
                tw.fw_g[s].clear();
                tw.fh_g[s].clear();
                tw.rw_g[s].clear();
                if (p2_hpf_enabled_) {
                    tw.fw_glob_g[s].clear();
                    tw.fw_stage_g[s].clear();
                    tw.rw_glob_g[s].clear();
                    tw.rw_stage_g[s].clear();
                }
                if (spatial_sub_enabled_) {
                    tw.sub_g[s].clear();
                }
            }
            tw.metrics = BatchMetrics{};
            const double inv_b = 1.0 / static_cast<double>(B);

            for (size_t i = beg; i < end; ++i) {
                accum_fn(batch[i], inv_b, tw);
            }
        };

        if (active_threads == 1) {
            compute_chunk(0);
        } else {
            std::vector<std::thread> ths;
            ths.reserve(static_cast<size_t>(active_threads));
            for (int tid = 0; tid < active_threads; ++tid) {
                ths.emplace_back(compute_chunk, tid);
            }
            for (auto& th : ths) th.join();
        }

        for (int tid = 0; tid < active_threads; ++tid) {
            const auto& m = work_[static_cast<size_t>(tid)].metrics;
            metrics.total_loss      += m.total_loss;
            metrics.value_loss      += m.value_loss;
            metrics.sigma_loss      += m.sigma_loss;
            metrics.bellman_loss    += m.bellman_loss;
            metrics.rmse_discs      += m.rmse_discs;
            metrics.mae_discs       += m.mae_discs;
            metrics.root_rmse_discs += m.root_rmse_discs;
            metrics.leaf_rmse_discs += m.leaf_rmse_discs;
            metrics.root_count      += m.root_count;
            metrics.leaf_count      += m.leaf_count;
            metrics.ts_count        += m.ts_count;
            metrics.ts_viol_count   += m.ts_viol_count;
        }
        metrics.rmse_discs = std::sqrt(metrics.rmse_discs / static_cast<double>(B));
        metrics.mae_discs /= static_cast<double>(B);
        metrics.root_rmse_discs = (metrics.root_count > 0)
            ? std::sqrt(metrics.root_rmse_discs / static_cast<double>(metrics.root_count))
            : 0.0;
        metrics.leaf_rmse_discs = (metrics.leaf_count > 0)
            ? std::sqrt(metrics.leaf_rmse_discs / static_cast<double>(metrics.leaf_count))
            : 0.0;
        metrics.ts_viol_rate = (metrics.ts_count > 0)
            ? (static_cast<double>(metrics.ts_viol_count) / static_cast<double>(metrics.ts_count))
            : 0.0;

        apply_sharded_updates(active_threads, cfg);
        return metrics;
    }

    void apply_sharded_updates(int active_threads, const TrainConfig& cfg, bool has_pairs = false) {
        const bool ema_on = (cfg.ema_decay > 0.0f);
        if (ema_on) {
            if (!ema_initialized_) init_ema_from_weights();
        } else {
            ema_initialized_ = false;
        }
        const double ema_d     = ema_on ? std::clamp(static_cast<double>(cfg.ema_decay), 1e-6, 0.999999) : 0.0;
        const double ema_log_d = ema_on ? std::log(ema_d) : 0.0;

        ++step_count_;
        ensure_bc_cache(cfg.beta1, cfg.beta2);
        const int reduce_shards = 4;

        auto update_shard = [&](int shard) {
            // Dense head partition across the 4 shards
            const size_t d_beg = (kDenseParams * static_cast<size_t>(shard)) / 4u;
            const size_t d_end = (kDenseParams * static_cast<size_t>(shard + 1)) / 4u;
            for (size_t idx = d_beg; idx < d_end; ++idx) {
                double g = 0.0;
                for (int t = 0; t < active_threads; ++t) {
                    g += work_[static_cast<size_t>(t)].dense_g[idx];
                }
                if (has_pairs) {
                    for (int t = 0; t < active_threads; ++t) {
                        g += pair_work_[static_cast<size_t>(t)].dense_g[idx];
                    }
                }
                if (g == 0.0) continue;
                apply_dense_adamw(idx, static_cast<float>(g), cfg, ema_on, ema_d, ema_log_d);
            }

            // Stamp-cleared sparse shard reduction in deterministic thread order t = 0..active_threads-1
            auto& sw = shard_work_[static_cast<size_t>(shard)];
            auto reduce_sparse = [&](const auto& get_vec, std::vector<float>& weights,
                                     std::vector<float>& m_vec, std::vector<float>& v_vec,
                                     std::vector<uint16_t>& t_vec,
                                     std::vector<float>* ema_vec, std::vector<uint32_t>* ema_st,
                                     float lr_scale, float clip_mag, float wd_val) {
                sw.touched.clear();
                const uint32_t stamp = ++sw.stamp_gen;
                if (stamp == 0) {
                    std::fill(sw.stamps.begin(), sw.stamps.end(), 0u);
                    sw.stamp_gen = 1u;
                }
                auto absorb_vec = [&](const std::vector<SparseKV>& pairs) {
                    for (const auto& kv : pairs) {
                        const uint32_t lidx = kv.idx >> 2;
                        if (sw.stamps[lidx] != sw.stamp_gen) {
                            sw.stamps[lidx] = sw.stamp_gen;
                            sw.acc[lidx] = kv.val;
                            sw.touched.push_back(kv.idx);
                        } else {
                            sw.acc[lidx] += kv.val;
                        }
                    }
                };
                for (int t = 0; t < active_threads; ++t) {
                    absorb_vec(get_vec(work_[static_cast<size_t>(t)]));
                }
                if (has_pairs) {
                    for (int t = 0; t < active_threads; ++t) {
                        absorb_vec(get_vec(pair_work_[static_cast<size_t>(t)]));
                    }
                }
                const double lr_eff = static_cast<double>(cfg.lr) * static_cast<double>(lr_scale);
                for (uint32_t idx : sw.touched) {
                    const double g = sw.acc[idx >> 2];
                    if (g == 0.0 && t_vec[idx] == 0u) {
                        if (wd_val != 0.0f) {
                            const float w_old = weights[idx];
                            if (ema_on && ema_vec != nullptr) {
                                lazy_ema_before_update(w_old, (*ema_st)[idx], (*ema_vec)[idx], step_count_, ema_log_d);
                            }
                            double w = static_cast<double>(w_old) * (1.0 - lr_eff * wd_val);
                            const float w_new = std::clamp(static_cast<float>(w), -clip_mag, clip_mag);
                            weights[idx] = w_new;
                            if (ema_on && ema_vec != nullptr) {
                                lazy_ema_after_update(w_new, (*ema_st)[idx], (*ema_vec)[idx], step_count_, ema_d);
                            }
                        }
                        continue;
                    }
                    const float w_old = weights[idx];
                    if (ema_on && ema_vec != nullptr) {
                        lazy_ema_before_update(w_old, (*ema_st)[idx], (*ema_vec)[idx], step_count_, ema_log_d);
                    }
                    if (t_vec[idx] < 65535u) ++t_vec[idx];
                    const uint16_t tc = t_vec[idx];
                    const double m = static_cast<double>(cfg.beta1) * m_vec[idx] + (1.0 - cfg.beta1) * g;
                    const double v = static_cast<double>(cfg.beta2) * v_vec[idx] + (1.0 - cfg.beta2) * g * g;
                    m_vec[idx] = static_cast<float>(m);
                    v_vec[idx] = static_cast<float>(v);
                    const double mhat = m * inv_bc1_at(tc);
                    const double vhat = v * inv_bc2_at(tc);
                    const double damp = (cfg.count_damp_n0 > 0.0f)
                        ? std::min(1.0, std::sqrt(static_cast<double>(tc) / static_cast<double>(cfg.count_damp_n0)))
                        : 1.0;
                    double w = static_cast<double>(w_old);
                    w -= lr_eff * (damp * (mhat / (std::sqrt(vhat) + cfg.eps)) + static_cast<double>(wd_val) * w);
                    const float w_new = std::clamp(static_cast<float>(w), -clip_mag, clip_mag);
                    weights[idx] = w_new;
                    if (ema_on && ema_vec != nullptr) {
                        lazy_ema_after_update(w_new, (*ema_st)[idx], (*ema_vec)[idx], step_count_, ema_d);
                    }
                }
            };

            const float wd_fw = (cfg.weight_decay > 0.0f && p2_hpf_enabled_) ? cfg.wd_fine : cfg.weight_decay;
            const float wd_rw = wd_fw;
            reduce_sparse([&](const ThreadWork& tw) -> const auto& { return tw.fw_g[shard]; },
                          fused_w_, m_fw_, v_fw_, t_fw_,
                          ema_on ? &ema_fw_ : nullptr, ema_on ? &ema_st_fw_ : nullptr,
                          16.0f, 2047.0f, wd_fw);
            sw.fw_touched = sw.touched;
            if (use_nonlinear_) {
                reduce_sparse([&](const ThreadWork& tw) -> const auto& { return tw.fh_g[shard]; },
                              fused_h_, m_fh_, v_fh_, t_fh_,
                              ema_on ? &ema_fh_ : nullptr, ema_on ? &ema_st_fh_ : nullptr,
                              1.0f, 127.0f, cfg.weight_decay);
            }
            reduce_sparse([&](const ThreadWork& tw) -> const auto& { return tw.rw_g[shard]; },
                          rest_w_, m_rw_, v_rw_, t_rw_,
                          ema_on ? &ema_rw_ : nullptr, ema_on ? &ema_st_rw_ : nullptr,
                          16.0f, 2047.0f, wd_rw);
            sw.rw_touched = sw.touched;

            if (p2_hpf_enabled_) {
                const float wd_g = (cfg.weight_decay > 0.0f) ? cfg.wd_glob  : 0.0f;
                const float wd_s = (cfg.weight_decay > 0.0f) ? cfg.wd_stage : 0.0f;
                reduce_sparse([&](const ThreadWork& tw) -> const auto& { return tw.fw_glob_g[shard]; },
                              fw_glob_, m_fw_glob_, v_fw_glob_, t_fw_glob_,
                              ema_on ? &ema_fw_glob_ : nullptr, ema_on ? &ema_st_fw_glob_ : nullptr,
                              16.0f, 2047.0f, wd_g);
                reduce_sparse([&](const ThreadWork& tw) -> const auto& { return tw.fw_stage_g[shard]; },
                              fw_stage_, m_fw_stage_, v_fw_stage_, t_fw_stage_,
                              ema_on ? &ema_fw_stage_ : nullptr, ema_on ? &ema_st_fw_stage_ : nullptr,
                              16.0f, 2047.0f, wd_s);
                reduce_sparse([&](const ThreadWork& tw) -> const auto& { return tw.rw_glob_g[shard]; },
                              rw_glob_, m_rw_glob_, v_rw_glob_, t_rw_glob_,
                              ema_on ? &ema_rw_glob_ : nullptr, ema_on ? &ema_st_rw_glob_ : nullptr,
                              16.0f, 2047.0f, wd_g);
                reduce_sparse([&](const ThreadWork& tw) -> const auto& { return tw.rw_stage_g[shard]; },
                              rw_stage_, m_rw_stage_, v_rw_stage_, t_rw_stage_,
                              ema_on ? &ema_rw_stage_ : nullptr, ema_on ? &ema_st_rw_stage_ : nullptr,
                              16.0f, 2047.0f, wd_s);
            }
            if (spatial_sub_enabled_) {
                const float wd_sb = (cfg.weight_decay > 0.0f) ? cfg.wd_sub : 0.0f;
                reduce_sparse([&](const ThreadWork& tw) -> const auto& { return tw.sub_g[shard]; },
                              sub_w_, m_sub_, v_sub_, t_sub_,
                              ema_on ? &ema_sub_w_ : nullptr, ema_on ? &ema_st_sub_ : nullptr,
                              16.0f, 2047.0f, wd_sb);
            }
        };

        if (active_threads == 1) {
            for (int s = 0; s < reduce_shards; ++s) update_shard(s);
        } else {
            ensure_pool(active_threads);
            pool_.ptr->run([&](int tid) {
                for (int s = tid; s < reduce_shards; s += active_threads) {
                    update_shard(s);
                }
            });
        }

        // Deterministic AdamW update for learnable ranking temperature theta_rank_[16]
        if (cfg.learn_rank_alpha) {
            std::array<double, kNumEo16Blocks> th_g{};
            for (int t = 0; t < active_threads; ++t) {
                for (const auto& kv : work_[static_cast<size_t>(t)].theta_g_list) {
                    if (kv.idx < kNumEo16Blocks) th_g[kv.idx] += kv.val;
                }
            }
            if (has_pairs) {
                for (int t = 0; t < active_threads; ++t) {
                    for (const auto& kv : pair_work_[static_cast<size_t>(t)].theta_g_list) {
                        if (kv.idx < kNumEo16Blocks) th_g[kv.idx] += kv.val;
                    }
                }
            }
            const double lr_th = static_cast<double>(cfg.lr); // lr_scale = 1.0f, wd = 0.0f
            for (int b = 0; b < kNumEo16Blocks; ++b) {
                const size_t bu = static_cast<size_t>(b);
                const double g = th_g[bu];
                if (g == 0.0) continue;
                const float cur_th = theta_rank_[bu];
                if ((cur_th >= 1.0f && g < 0.0) || (cur_th <= -1.0f && g > 0.0)) continue;
                if (t_theta_[bu] < 65535u) ++t_theta_[bu];
                const uint16_t tc = t_theta_[bu];
                const double m = static_cast<double>(cfg.beta1) * m_theta_[bu] + (1.0 - cfg.beta1) * g;
                const double v = static_cast<double>(cfg.beta2) * v_theta_[bu] + (1.0 - cfg.beta2) * g * g;
                m_theta_[bu] = static_cast<float>(m);
                v_theta_[bu] = static_cast<float>(v);
                const double mhat = m * inv_bc1_at(tc);
                const double vhat = v * inv_bc2_at(tc);
                double th = static_cast<double>(theta_rank_[bu]);
                th -= lr_th * (mhat / (std::sqrt(vhat) + cfg.eps));
                theta_rank_[bu] = std::clamp(static_cast<float>(th), -1.0f, 1.0f);
            }
        }

        // Post-join race-free same-parity adjacent-ply smoothing for both rest_w_ and fused_w_
        if (cfg.ply_smooth_lambda > 0.0f) {
            const double alpha_s = static_cast<double>(cfg.ply_smooth_lambda);
            std::vector<std::pair<uint32_t, float>> rw_updates;
            std::vector<std::pair<uint32_t, float>> fw_updates;

            for (int s = 0; s < reduce_shards; ++s) {
                const auto& sw = shard_work_[static_cast<size_t>(s)];
                for (uint32_t idx : sw.rw_touched) {
                    const int ply_c = static_cast<int>(idx / static_cast<uint32_t>(kRest40States));
                    const uint32_t state = idx % static_cast<uint32_t>(kRest40States);
                    double sum_nbr = 0.0;
                    int cnt_nbr = 0;
                    if (ply_c >= 2) {
                        sum_nbr += rest_w_[static_cast<size_t>(ply_c - 2) * kRest40States + state];
                        ++cnt_nbr;
                    }
                    if (ply_c + 2 < kNumPlies) {
                        sum_nbr += rest_w_[static_cast<size_t>(ply_c + 2) * kRest40States + state];
                        ++cnt_nbr;
                    }
                    if (cnt_nbr > 0) {
                        const double avg = sum_nbr / static_cast<double>(cnt_nbr);
                        const double cur = static_cast<double>(rest_w_[idx]);
                        const float nv = std::clamp(static_cast<float>(cur - alpha_s * (cur - avg)), -2047.0f, 2047.0f);
                        rw_updates.emplace_back(idx, nv);
                    }
                }
                for (uint32_t idx : sw.fw_touched) {
                    const uint32_t flat  = idx >> 2;
                    const int      sub   = static_cast<int>(idx & 3u);
                    const int      blk   = static_cast<int>(flat / static_cast<uint32_t>(kFusedStates));
                    const uint32_t state = flat % static_cast<uint32_t>(kFusedStates);
                    const int      ply_c = (blk / 2) * 8 + sub * 2 + (blk & 1);
                    if (ply_c < 0 || ply_c >= kNumPlies) continue;

                    double sum_nbr = 0.0;
                    int cnt_nbr = 0;
                    for (int delta : {-2, 2}) {
                        const int np = ply_c + delta;
                        if (np < 0 || np >= kNumPlies) continue;
                        const int nblk = (np / 8) * 2 + (np & 1);
                        const int nsub = (np / 2) & 3;
                        const size_t nidx = (static_cast<size_t>(nblk) * kFusedStates + state) * 4u
                                          + static_cast<size_t>(nsub);
                        sum_nbr += fused_w_[nidx];
                        ++cnt_nbr;
                    }
                    if (cnt_nbr > 0) {
                        const double avg = sum_nbr / static_cast<double>(cnt_nbr);
                        const double cur = static_cast<double>(fused_w_[idx]);
                        const float nv = std::clamp(static_cast<float>(cur - alpha_s * (cur - avg)), -2047.0f, 2047.0f);
                        fw_updates.emplace_back(idx, nv);
                    }
                }
            }
            for (const auto& kv : rw_updates) {
                const float prev = rest_w_[kv.first];
                rest_w_[kv.first] = kv.second;
                if (ema_on) {
                    ema_rw_[kv.first] = static_cast<float>(
                        static_cast<double>(ema_rw_[kv.first]) + (1.0 - ema_d) * (static_cast<double>(kv.second) - static_cast<double>(prev))
                    );
                }
            }
            for (const auto& kv : fw_updates) {
                const float prev = fused_w_[kv.first];
                fused_w_[kv.first] = kv.second;
                if (ema_on) {
                    ema_fw_[kv.first] = static_cast<float>(
                        static_cast<double>(ema_fw_[kv.first]) + (1.0 - ema_d) * (static_cast<double>(kv.second) - static_cast<double>(prev))
                    );
                }
            }
        }
    }

    static CanonMap build_canon_map() {
        CanonMap cm{};
        const auto& tbl = EvalT::tables();
        uint32_t pow3_arr[11];
        pow3_arr[0] = 1;
        for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;

        for (int tid = 0; tid < kNumTypes; ++tid) {
            const auto& ts = tbl.types[tid];
            cm.to_canon[tid].resize(ts.state_count);
            if (ts.num_stab <= 1) {
                for (uint32_t s = 0; s < ts.state_count; ++s) {
                    cm.to_canon[tid][s] = s;
                }
                continue;
            }
            uint8_t digits[10]{};
            for (uint32_t s = 0; s < ts.state_count; ++s) {
                uint32_t tmp = s;
                for (int i = 0; i < ts.num_cells; ++i) {
                    digits[i] = static_cast<uint8_t>(tmp % 3u);
                    tmp /= 3u;
                }
                uint32_t canon = s;
                for (int si = 1; si < ts.num_stab; ++si) {
                    uint32_t ps = 0;
                    for (int i = 0; i < ts.num_cells; ++i) {
                        ps += static_cast<uint32_t>(digits[ts.stab_perms[si][i]]) * pow3_arr[i];
                    }
                    if (ps < canon) canon = ps;
                }
                cm.to_canon[tid][s] = canon;
            }
        }

        // E1-2: Spatial sub-tuple canonical projections for 7 large pattern types
        cm.fused_rel_to_sub.assign(kFusedStates, -1);
        cm.rest_rel_to_sub.assign(kRest40States, -1);

        struct SubSpec {
            int tid;
            int k;
            int pos[8];
        };
        const std::array<SubSpec, 7> sub_specs = {{
            { 0, 8, {0, 1, 2, 3, 4, 5, 6, 7}}, // edge+2X -> 8-cell edge (6561)
            { 1, 6, {0, 1, 3, 4, 2, 6, 0, 0}}, // 3x3_corner -> 6-cell corner (729)
            { 7, 6, {0, 1, 2, 5, 6, 7, 0, 0}}, // 2x5_corner -> 2x3 corner (729)
            { 8, 8, {0, 1, 2, 3, 4, 5, 6, 7}}, // edge+2C -> 8-cell edge (6561)
            { 9, 6, {0, 1, 2, 4, 5, 7, 0, 0}}, // tri_10 -> 6-cell triangle (729)
            {10, 7, {0, 1, 2, 3, 4, 6, 8, 0}}, // 3x3+diag33 -> 7-cell core (2187)
            {11, 6, {0, 1, 2, 3, 4, 5, 0, 0}}  // mid_edge_10 -> 6-cell outer mid-edge (729)
        }};

        int32_t sub_offset = 0;
        for (const auto& ss : sub_specs) {
            const auto& ts = tbl.types[ss.tid];
            // Locate base pattern cells (sym==0 identity is always first instance of type_id)
            const typename EvalT::PatSpec* base_pat = nullptr;
            for (int p = 0; p < kNumPatterns; ++p) {
                if (tbl.pats[p].type_id == ss.tid) {
                    base_pat = &tbl.pats[p];
                    break;
                }
            }
            if (!base_pat) continue;

            uint8_t sub_cells[8]{};
            uint64_t sub_mask = 0ULL;
            for (int j = 0; j < ss.k; ++j) {
                sub_cells[j] = base_pat->cells[ss.pos[j]];
                sub_mask |= (1ULL << sub_cells[j]);
            }

            // Compute stabilizer permutations of this sub-tuple under D4
            uint8_t sub_stab_perms[8][8]{};
            int n_sub_stab = 0;
            for (int sym = 0; sym < 8; ++sym) {
                uint64_t m = 0ULL;
                uint8_t tr_sq[8]{};
                for (int j = 0; j < ss.k; ++j) {
                    tr_sq[j] = static_cast<uint8_t>(eval::d4_sq(sub_cells[j], sym));
                    m |= (1ULL << tr_sq[j]);
                }
                if (m == sub_mask) {
                    for (int j = 0; j < ss.k; ++j) {
                        for (int q = 0; q < ss.k; ++q) {
                            if (tr_sq[j] == sub_cells[q]) {
                                sub_stab_perms[n_sub_stab][j] = static_cast<uint8_t>(q);
                                break;
                            }
                        }
                    }
                    ++n_sub_stab;
                }
            }

            const uint32_t sub_sc = pow3_arr[ss.k];
            std::vector<uint32_t> sub_canon(sub_sc, 0u);
            for (uint32_t subs = 0; subs < sub_sc; ++subs) {
                uint8_t sd[8]{};
                uint32_t tmp = subs;
                for (int j = 0; j < ss.k; ++j) {
                    sd[j] = static_cast<uint8_t>(tmp % 3u);
                    tmp /= 3u;
                }
                uint32_t best = subs;
                for (int si = 1; si < n_sub_stab; ++si) {
                    uint32_t cand = 0u;
                    for (int j = 0; j < ss.k; ++j) {
                        cand += static_cast<uint32_t>(sd[sub_stab_perms[si][j]]) * pow3_arr[j];
                    }
                    if (cand < best) best = cand;
                }
                sub_canon[subs] = best;
            }

            cm.sub_flat_idx[ss.tid].resize(ts.state_count);
            for (uint32_t s = 0; s < ts.state_count; ++s) {
                const uint32_t cs = cm.to_canon[ss.tid][s];
                uint8_t pd[10]{};
                uint32_t tmp = cs;
                for (int i = 0; i < ts.num_cells; ++i) {
                    pd[i] = static_cast<uint8_t>(tmp % 3u);
                    tmp /= 3u;
                }
                uint32_t sub_s = 0u;
                for (int j = 0; j < ss.k; ++j) {
                    sub_s += static_cast<uint32_t>(pd[ss.pos[j]]) * pow3_arr[j];
                }
                const int32_t flat = sub_offset + static_cast<int32_t>(sub_canon[sub_s]);
                cm.sub_flat_idx[ss.tid][s] = flat;
                if (ts.group < 2) {
                    cm.fused_rel_to_sub[ts.table_offset + s] = flat;
                } else {
                    cm.rest_rel_to_sub[ts.table_offset + s] = flat;
                }
            }
            sub_offset += static_cast<int32_t>(sub_sc);
        }
        return cm;
    }

    bool use_nonlinear_       = true;
    bool p2_hpf_enabled_      = false;
    bool spatial_sub_enabled_ = false;
    bool ema_initialized_     = false;
    uint64_t step_count_      = 0;

    std::vector<float> fused_w_, m_fw_, v_fw_;
    std::vector<uint16_t> t_fw_;
    std::vector<float> fused_h_, m_fh_, v_fh_;
    std::vector<uint16_t> t_fh_;
    std::vector<float> rest_w_,  m_rw_, v_rw_;
    std::vector<uint16_t> t_rw_;
    std::vector<float> dense_,   m_d_,  v_d_;
    std::vector<uint16_t> t_d_;

    // P2-HPF hierarchy arrays (parity-preserving 2x global & 16x stage tables)
    std::vector<float> fw_glob_,  m_fw_glob_,  v_fw_glob_;  std::vector<uint16_t> t_fw_glob_;
    std::vector<float> fw_stage_, m_fw_stage_, v_fw_stage_; std::vector<uint16_t> t_fw_stage_;
    std::vector<float> rw_glob_,  m_rw_glob_,  v_rw_glob_;  std::vector<uint16_t> t_rw_glob_;
    std::vector<float> rw_stage_, m_rw_stage_, v_rw_stage_; std::vector<uint16_t> t_rw_stage_;

    // E1-1: learnable Soft-WDL & L_rank inverse temperature theta_rank_[16]
    std::array<float, kNumEo16Blocks>    theta_rank_{};
    std::array<float, kNumEo16Blocks>    m_theta_{};
    std::array<float, kNumEo16Blocks>    v_theta_{};
    std::array<uint16_t, kNumEo16Blocks> t_theta_{};

    // E1-2: Spatial sub-tuple virtual factorization arrays (16 * 18,225)
    std::vector<float>    sub_w_, m_sub_, v_sub_;
    std::vector<uint16_t> t_sub_;

    // E1-2: Persisted Empirical Bayes observation counts from .p2zfp v3
    std::vector<uint16_t> eb_base_fw_, eb_base_rw_, eb_base_fw_stage_, eb_base_rw_stage_;

    // Lazy Exact EMA shadow arrays + per-element last sync step
    std::vector<float> ema_fw_, ema_fh_, ema_rw_, ema_d_;
    std::vector<uint32_t> ema_st_fw_, ema_st_fh_, ema_st_rw_, ema_st_d_;
    std::vector<float> ema_fw_glob_, ema_fw_stage_, ema_rw_glob_, ema_rw_stage_;
    std::vector<uint32_t> ema_st_fw_glob_, ema_st_fw_stage_, ema_st_rw_glob_, ema_st_rw_stage_;
    std::vector<float>    ema_sub_w_;
    std::vector<uint32_t> ema_st_sub_;

    std::vector<double> inv_bc1_, inv_bc2_;
    float cached_beta1_ = -1.0f;
    float cached_beta2_ = -1.0f;

    struct CopyResetPool {
        std::unique_ptr<core::LocalTrainerPool> ptr;
        CopyResetPool() = default;
        CopyResetPool(const CopyResetPool&) {}
        CopyResetPool& operator=(const CopyResetPool&) { ptr.reset(); return *this; }
        CopyResetPool(CopyResetPool&&) noexcept = default;
        CopyResetPool& operator=(CopyResetPool&&) noexcept = default;
    };

    void ensure_pool(int active_threads) {
        if (active_threads > 1 && (!pool_.ptr || pool_.ptr->num_threads() != active_threads)) {
            pool_.ptr = std::make_unique<core::LocalTrainerPool>(active_threads);
        }
    }

    std::vector<ThreadWork> work_;
    std::vector<ThreadWork> pair_work_;
    std::array<ShardReduceWork, 4> shard_work_;
    CopyResetPool pool_;
};

// =============================================================================
// Candidate B Native C++17 Trainer (L2HybridEval<PatchProjDim> FP32 + Deterministic 4T)
// =============================================================================
template <int PatchProjDim = 8>
class L2HybridTrainer {
public:
    static_assert(PatchProjDim == 8 || PatchProjDim == 16,
                  "L2HybridTrainer supports PatchProjDim == 8 or 16");
    using EvalT = eval::L2HybridEval<PatchProjDim>;

    static constexpr int kNumPlies      = EvalT::kNumPlies;
    static constexpr int kNumEo16Blocks = EvalT::kNumEo16Blocks;
    static constexpr int kAtomDim       = EvalT::kAtomDim;
    static constexpr int kPatchLutDim   = EvalT::kPatchLutDim;
    static constexpr int kPatchProjDim  = PatchProjDim;
    static constexpr int kFmOutDim      = EvalT::kFmOutDim;
    static constexpr int kPatchOutDim   = EvalT::kPatchOutDim;
    static constexpr int kHeadInDim     = EvalT::kHeadInDim;

    // Flat parameter layout sizes & offsets matching L2HybridEval<PatchProjDim>::Weights 1-to-1
    static constexpr size_t kSzCorner6    = 729u * kAtomDim;
    static constexpr size_t kSzEdgeOut6   = 729u * kAtomDim;
    static constexpr size_t kSzEdgeMid6   = 729u * kAtomDim;
    static constexpr size_t kSzDiag5      = 243u * kAtomDim;
    static constexpr size_t kSzSubDiag6   = 729u * kAtomDim;
    static constexpr size_t kSzCenter5    = 243u * kAtomDim;
    static constexpr size_t kSzFilmGamma  = static_cast<size_t>(kNumPlies) * kFmOutDim;
    static constexpr size_t kSzFilmBeta   = static_cast<size_t>(kNumPlies) * kFmOutDim;
    static constexpr size_t kSzPatchLut   = 5u * 81u * kPatchLutDim;
    static constexpr size_t kSzPatchBiasC = kPatchLutDim;
    static constexpr size_t kSzPatchBiasE = kPatchLutDim;
    static constexpr size_t kSzWCornerP   = static_cast<size_t>(PatchProjDim / 4) * 8u * 16u;
    static constexpr size_t kSzBCornerP   = PatchProjDim;
    static constexpr size_t kSzWEdgeP     = kSzWCornerP;
    static constexpr size_t kSzBEdgeP     = PatchProjDim;
    static constexpr size_t kSzWH1        = static_cast<size_t>(kNumEo16Blocks) * 8u * static_cast<size_t>(kHeadInDim / 4) * 16u;
    static constexpr size_t kSzBH1        = static_cast<size_t>(kNumPlies) * 32u;
    static constexpr size_t kSzWH2        = static_cast<size_t>(kNumPlies) * 4u * 8u * 16u;
    static constexpr size_t kSzBH2        = static_cast<size_t>(kNumPlies) * 16u;
    static constexpr size_t kSzWH3        = static_cast<size_t>(kNumPlies) * 1u * 4u * 16u;
    static constexpr size_t kSzBH3        = static_cast<size_t>(kNumPlies) * 4u;

    static constexpr size_t kOffCorner6    = 0;
    static constexpr size_t kOffEdgeOut6   = kOffCorner6    + kSzCorner6;
    static constexpr size_t kOffEdgeMid6   = kOffEdgeOut6   + kSzEdgeOut6;
    static constexpr size_t kOffDiag5      = kOffEdgeMid6   + kSzEdgeMid6;
    static constexpr size_t kOffSubDiag6   = kOffDiag5      + kSzDiag5;
    static constexpr size_t kOffCenter5    = kOffSubDiag6   + kSzSubDiag6;
    static constexpr size_t kOffFilmGamma  = kOffCenter5    + kSzCenter5;
    static constexpr size_t kOffFilmBeta   = kOffFilmGamma  + kSzFilmGamma;
    static constexpr size_t kOffPatchLut   = kOffFilmBeta   + kSzFilmBeta;
    static constexpr size_t kOffPatchBiasC = kOffPatchLut   + kSzPatchLut;
    static constexpr size_t kOffPatchBiasE = kOffPatchBiasC + kSzPatchBiasC;
    static constexpr size_t kOffWCornerP   = kOffPatchBiasE + kSzPatchBiasE;
    static constexpr size_t kOffBCornerP   = kOffWCornerP   + kSzWCornerP;
    static constexpr size_t kOffWEdgeP     = kOffBCornerP   + kSzBCornerP;
    static constexpr size_t kOffBEdgeP     = kOffWEdgeP     + kSzWEdgeP;
    static constexpr size_t kOffWH1        = kOffBEdgeP     + kSzBEdgeP;
    static constexpr size_t kOffBH1        = kOffWH1        + kSzWH1;
    static constexpr size_t kOffWH2        = kOffBH1        + kSzBH1;
    static constexpr size_t kOffBH2        = kOffWH2        + kSzWH2;
    static constexpr size_t kOffWH3        = kOffBH2        + kSzBH2;
    static constexpr size_t kOffBH3        = kOffWH3        + kSzWH3;
    static constexpr size_t kTotalParams   = kOffBH3        + kSzBH3;

    struct SymTables {
        std::array<uint16_t, 729> corner6_canon{};
        std::array<uint16_t, 243> center5_canon{};
    };

    static const SymTables& sym_tables() {
        static const SymTables st = build_sym_tables();
        return st;
    }

    explicit L2HybridTrainer(uint64_t seed = 0xB2026001ULL) {
        params_.resize(kTotalParams);
        m_.resize(kTotalParams);
        v_.resize(kTotalParams);
        t_.assign(kTotalParams, static_cast<uint16_t>(0));
        init_deterministic(seed);
    }

    uint64_t step_count() const noexcept { return step_count_; }
    void set_step_count(uint64_t s) noexcept { step_count_ = s; }

    // Dead-Zero Prevention + Exact Step-0 Zero Output:
    // - Hidden embeddings, LUTs, projections, w_h1, w_h2 initialized with deterministic He-scale randoms
    // - film_gamma = 64.0f (identity 1.0x), film_beta = 0.0f
    // - Positive biases before SCReLU prevent dead activations
    // - Final head w_h3 = 0, b_h3 = 0 -> guarantees step-0 score == 0, sigma == 0!
    void init_deterministic(uint64_t seed) {
        std::fill(params_.begin(), params_.end(), 0.0f);
        uint64_t st = seed ^ 0xB1D2E3F4A5B6C7D8ULL;
        auto rng = [&]() -> float {
            uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z ^= (z >> 31);
            const double u = static_cast<double>(z >> 11) * (1.0 / static_cast<double>(1ULL << 53));
            return static_cast<float>(u * 2.0 - 1.0);
        };

        const auto& sym = sym_tables();
        const auto& gm  = EvalT::geom();

        auto init_atom = [&](size_t off, int nstates, const uint16_t* canon_tbl, float mag) {
            for (int s = 0; s < nstates; ++s) {
                const int c = canon_tbl ? static_cast<int>(canon_tbl[s]) : s;
                if (c == s) {
                    for (int d = 0; d < kAtomDim; ++d) {
                        params_[off + static_cast<size_t>(s) * kAtomDim + d] = rng() * mag;
                    }
                } else {
                    for (int d = 0; d < kAtomDim; ++d) {
                        params_[off + static_cast<size_t>(s) * kAtomDim + d] =
                            params_[off + static_cast<size_t>(c) * kAtomDim + d];
                    }
                }
            }
        };

        init_atom(kOffCorner6,  729, sym.corner6_canon.data(), 24.0f);
        init_atom(kOffEdgeOut6, 729, nullptr,                  24.0f);
        init_atom(kOffEdgeMid6, 729, nullptr,                  24.0f);
        init_atom(kOffDiag5,    243, nullptr,                  24.0f);
        init_atom(kOffSubDiag6, 729, nullptr,                  24.0f);
        init_atom(kOffCenter5,  243, sym.center5_canon.data(), 24.0f);

        std::fill_n(params_.begin() + kOffFilmGamma, kSzFilmGamma, 64.0f);
        std::fill_n(params_.begin() + kOffFilmBeta,  kSzFilmBeta,  0.0f);

        for (int tbl = 0; tbl < 5; ++tbl) {
            const bool canon_t = (tbl == 0 || tbl == 2);
            for (int s = 0; s < 81; ++s) {
                const int c = canon_t ? static_cast<int>(gm.canon_swap12[s]) : s;
                const size_t dst = kOffPatchLut + (static_cast<size_t>(tbl) * 81u + s) * kPatchLutDim;
                const size_t src = kOffPatchLut + (static_cast<size_t>(tbl) * 81u + c) * kPatchLutDim;
                if (c == s) {
                    for (int d = 0; d < kPatchLutDim; ++d) params_[dst + d] = rng() * 24.0f;
                } else {
                    for (int d = 0; d < kPatchLutDim; ++d) params_[dst + d] = params_[src + d];
                }
            }
        }

        std::fill_n(params_.begin() + kOffPatchBiasC, kSzPatchBiasC, 128.0f);
        std::fill_n(params_.begin() + kOffPatchBiasE, kSzPatchBiasE, 128.0f);

        for (size_t i = 0; i < kSzWCornerP; ++i) params_[kOffWCornerP + i] = rng() * 20.0f;
        std::fill_n(params_.begin() + kOffBCornerP, kSzBCornerP, 0.0f);
        for (size_t i = 0; i < kSzWEdgeP; ++i)   params_[kOffWEdgeP + i]   = rng() * 20.0f;
        std::fill_n(params_.begin() + kOffBEdgeP,   kSzBEdgeP,   0.0f);

        for (size_t i = 0; i < kSzWH1; ++i) params_[kOffWH1 + i] = rng() * 14.0f;
        std::fill_n(params_.begin() + kOffBH1, kSzBH1, 2048.0f);

        for (size_t i = 0; i < kSzWH2; ++i) params_[kOffWH2 + i] = rng() * 20.0f;
        std::fill_n(params_.begin() + kOffBH2, kSzBH2, 2048.0f);

        // Final head strictly zero-initialized
        std::fill_n(params_.begin() + kOffWH3, kSzWH3, 0.0f);
        std::fill_n(params_.begin() + kOffBH3, kSzBH3, 0.0f);

        reset_optimizer();
    }

    // Non-zero w_h3 / b_h3 randomization for gradient check coverage of ALL upstream modules.
    void randomize_all_for_grad_check(uint64_t seed) {
        init_deterministic(seed);
        uint64_t st = seed ^ 0x9988776655443322ULL;
        auto rng = [&]() -> float {
            uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z ^= (z >> 31);
            const double u = static_cast<double>(z >> 11) * (1.0 / static_cast<double>(1ULL << 53));
            return static_cast<float>(u * 2.0 - 1.0);
        };
        for (size_t i = 0; i < kSzFilmGamma; ++i) params_[kOffFilmGamma + i] = 64.0f + rng() * 24.0f;
        for (size_t i = 0; i < kSzFilmBeta; ++i)  params_[kOffFilmBeta + i]  = rng() * 16.0f;
        for (size_t i = 0; i < kSzBCornerP; ++i)  params_[kOffBCornerP + i]  = rng() * 128.0f;
        for (size_t i = 0; i < kSzBEdgeP; ++i)    params_[kOffBEdgeP + i]    = rng() * 128.0f;
        for (int p = 0; p < kNumPlies; ++p) {
            for (int o = 0; o < 2; ++o) {
                for (int in = 0; in < 16; ++in) {
                    params_[kOffWH3 + static_cast<size_t>(p) * 64u + eval::sdot_weight_offset(16, o, in)] =
                        rng() * 24.0f;
                }
            }
            params_[kOffBH3 + static_cast<size_t>(p) * 4u + 0u] = rng() * 128.0f;
            params_[kOffBH3 + static_cast<size_t>(p) * 4u + 1u] = rng() * 256.0f;
        }
    }

    void reset_optimizer() {
        std::fill(m_.begin(), m_.end(), 0.0f);
        std::fill(v_.begin(), v_.end(), 0.0f);
        std::fill(t_.begin(), t_.end(), static_cast<uint16_t>(0));
        step_count_ = 0;
    }

    struct ForwardOut {
        double pred_discs = 0.0;
        double u_sigma    = 0.0;
        double fast_discs = 0.0;
    };

    ForwardOut forward_fp32(uint64_t P, uint64_t O, int ply, bool qat = false) const noexcept {
        ForwardCache fc{};
        return forward_with_cache(P, O, ply, qat, fc);
    }

    double eval_sample_loss(const TrainBatchItem& item, const TrainConfig& cfg) const noexcept {
        const auto fo = forward_fp32(item.sample.P, item.sample.O, item.sample.ply, cfg.qat_enabled);
        const auto spec = detail::eval_value_loss_and_grad(item.sample, fo.pred_discs, fo.u_sigma, cfg);
        double d_u = 0.0;
        const double l_sig = spec.use_sigma
            ? detail::sigma_nll_loss_and_grad(fo.u_sigma, fo.pred_discs, spec.target, cfg.sigma_loss_weight, d_u)
            : 0.0;
        double l_bell = 0.0;
        if (spec.use_bellman && cfg.bellman_weight > 0.0f && item.has_next) {
            const auto fo_nxt = forward_fp32(item.next_sample.P, item.next_sample.O,
                                             item.next_sample.ply, cfg.qat_enabled);
            const double sign = ((item.next_sample.flags & FLAG_AFTER_PASS) != 0u) ? 1.0 : -1.0;
            double d_dummy = 0.0;
            l_bell = static_cast<double>(cfg.bellman_weight) *
                     detail::huber_loss_and_grad(fo.pred_discs, sign * fo_nxt.pred_discs,
                                                 cfg.huber_delta, d_dummy);
        }
        return spec.l_val + l_sig + l_bell;
    }

    BatchMetrics train_step(const std::vector<TrainBatchItem>& batch, const TrainConfig& cfg) {
        BatchMetrics metrics{};
        if (batch.empty()) return metrics;

        const int nthreads = std::max(1, cfg.num_threads);
        const size_t B = batch.size();
        const int active_threads = std::min<int>(nthreads, static_cast<int>(B));

        ensure_workspace(active_threads);

        auto compute_chunk = [&](int tid) {
            const size_t beg = (B * static_cast<size_t>(tid)) / static_cast<size_t>(active_threads);
            const size_t end = (B * static_cast<size_t>(tid + 1)) / static_cast<size_t>(active_threads);
            auto& tw = work_[static_cast<size_t>(tid)];
            std::fill(tw.grad.begin(), tw.grad.end(), 0.0);
            tw.metrics = BatchMetrics{};
            const double inv_b = 1.0 / static_cast<double>(B);

            for (size_t i = beg; i < end; ++i) {
                accumulate_sample_grad(batch[i], cfg, inv_b, tw);
            }
        };

        if (active_threads == 1) {
            compute_chunk(0);
        } else {
            std::vector<std::thread> ths;
            ths.reserve(static_cast<size_t>(active_threads));
            for (int tid = 0; tid < active_threads; ++tid) {
                ths.emplace_back(compute_chunk, tid);
            }
            for (auto& th : ths) th.join();
        }

        for (int tid = 0; tid < active_threads; ++tid) {
            const auto& m = work_[static_cast<size_t>(tid)].metrics;
            metrics.total_loss      += m.total_loss;
            metrics.value_loss      += m.value_loss;
            metrics.sigma_loss      += m.sigma_loss;
            metrics.bellman_loss    += m.bellman_loss;
            metrics.rmse_discs      += m.rmse_discs;
            metrics.mae_discs       += m.mae_discs;
            metrics.root_rmse_discs += m.root_rmse_discs;
            metrics.root_count      += m.root_count;
            metrics.ts_count        += m.ts_count;
            metrics.ts_viol_count   += m.ts_viol_count;
        }
        metrics.rmse_discs = std::sqrt(metrics.rmse_discs / static_cast<double>(B));
        metrics.mae_discs /= static_cast<double>(B);
        metrics.root_rmse_discs = (metrics.root_count > 0)
            ? std::sqrt(metrics.root_rmse_discs / static_cast<double>(metrics.root_count))
            : 0.0;
        metrics.ts_viol_rate = (metrics.ts_count > 0)
            ? (static_cast<double>(metrics.ts_viol_count) / static_cast<double>(metrics.ts_count))
            : 0.0;

        // Deterministic Barrier + 4-way Parameter Partitioned AdamW (NO Hogwild!)
        ++step_count_;
        ensure_bc_cache(cfg.beta1, cfg.beta2);

        auto reduce_shard = [&](int shard) {
            const size_t beg = (kTotalParams * static_cast<size_t>(shard)) / 4u;
            const size_t end = (kTotalParams * static_cast<size_t>(shard + 1)) / 4u;
            for (size_t idx = beg; idx < end; ++idx) {
                double g = 0.0;
                for (int t = 0; t < active_threads; ++t) {
                    g += work_[static_cast<size_t>(t)].grad[idx];
                }
                if (g == 0.0) continue;
                apply_param_adamw(idx, static_cast<float>(g), cfg);
            }
        };

        if (active_threads == 1) {
            for (int s = 0; s < 4; ++s) reduce_shard(s);
        } else {
            ensure_pool(active_threads);
            pool_.ptr->run([&](int tid) {
                for (int s = tid; s < 4; s += active_threads) {
                    reduce_shard(s);
                }
            });
        }

        return metrics;
    }

    std::vector<double> compute_analytical_gradients(const std::vector<TrainBatchItem>& batch,
                                                     const TrainConfig& cfg) {
        std::vector<double> g(kTotalParams, 0.0);
        if (batch.empty()) return g;
        ThreadWork tw{};
        tw.grad.assign(kTotalParams, 0.0);
        const double inv_b = 1.0 / static_cast<double>(batch.size());
        for (const auto& it : batch) {
            accumulate_sample_grad(it, cfg, inv_b, tw);
        }
        return tw.grad;
    }

    const std::vector<float>& params() const noexcept { return params_; }
    std::vector<float>& mut_params() noexcept { return params_; }

private:
    struct ThreadWork {
        std::vector<double> grad;
        BatchMetrics metrics{};
    };

    struct ForwardCache {
        int ply_c = 0;
        int eo16_blk = 0;

        // Module 1 saved state
        size_t q_atom_off[4][9]{};
        double q_vecs[4][kAtomDim]{};
        bool   q_active[4][kAtomDim]{};
        double sk[4][kAtomDim]{};
        double s_all[kAtomDim]{};
        double fm_raw[kFmOutDim]{};
        bool   fm_raw_active[kFmOutDim]{};
        uint8_t q_argmax[kAtomDim]{};
        bool   fm_out_active[kFmOutDim]{};

        // Module 2 saved state (0 = 4 corners, 1 = 4 edges)
        size_t patch_lut_off[2][4][4]{};
        double patch_a[2][4][kPatchLutDim]{};
        bool   patch_a_active[2][4][kPatchLutDim]{};
        double patch_act[2][4][kPatchLutDim]{};
        double patch_q[2][4][PatchProjDim]{};
        bool   patch_q_active[2][4][PatchProjDim]{};
        uint8_t patch_argmax[2][PatchProjDim]{};
        bool   patch_sum_active[2][PatchProjDim]{};

        // Head saved state
        double head_in[kHeadInDim]{};
        double u1[32]{};
        bool   u1_active[32]{};
        double h1_act[32]{};
        double u2[16]{};
        bool   u2_active[16]{};
        double h2_act[16]{};
        double pred_discs = 0.0;
        double u_sigma    = 0.0;
    };

    void ensure_workspace(int nthreads) {
        if (static_cast<int>(work_.size()) < nthreads) {
            work_.resize(static_cast<size_t>(nthreads));
        }
        for (int t = 0; t < nthreads; ++t) {
            work_[static_cast<size_t>(t)].grad.resize(kTotalParams);
        }
    }

    static inline void param_tier(size_t idx, float& lr_scale, float& clip_mag) noexcept {
        if (idx < kOffPatchBiasC) {
            lr_scale = 1.0f;
            clip_mag = 127.0f;
        } else if (idx < kOffWCornerP) {
            lr_scale = 4.0f;
            clip_mag = 511.0f;
        } else if (idx < kOffBCornerP) {
            lr_scale = 1.0f;
            clip_mag = 127.0f;
        } else if (idx < kOffWEdgeP) {
            lr_scale = 16.0f;
            clip_mag = 8192.0f;
        } else if (idx < kOffBEdgeP) {
            lr_scale = 1.0f;
            clip_mag = 127.0f;
        } else if (idx < kOffWH1) {
            lr_scale = 16.0f;
            clip_mag = 8192.0f;
        } else if (idx < kOffBH1) {
            lr_scale = 1.0f;
            clip_mag = 127.0f;
        } else if (idx < kOffWH2) {
            lr_scale = 16.0f;
            clip_mag = 8192.0f;
        } else if (idx < kOffBH2) {
            lr_scale = 1.0f;
            clip_mag = 127.0f;
        } else if (idx < kOffWH3) {
            lr_scale = 16.0f;
            clip_mag = 8192.0f;
        } else if (idx < kOffBH3) {
            lr_scale = 1.0f;
            clip_mag = 127.0f;
        } else {
            lr_scale = 16.0f;
            clip_mag = 8192.0f;
        }
    }

    static constexpr size_t kBcCacheSize = 16384u;

    void ensure_bc_cache(float beta1, float beta2) {
        if (!inv_bc1_.empty() && cached_beta1_ == beta1 && cached_beta2_ == beta2) return;
        inv_bc1_.resize(kBcCacheSize, 1.0);
        inv_bc2_.resize(kBcCacheSize, 1.0);
        double p1 = 1.0, p2 = 1.0;
        for (size_t t = 1; t < kBcCacheSize; ++t) {
            p1 *= static_cast<double>(beta1);
            p2 *= static_cast<double>(beta2);
            inv_bc1_[t] = 1.0 / std::max(1e-12, 1.0 - p1);
            inv_bc2_[t] = 1.0 / std::max(1e-12, 1.0 - p2);
        }
        cached_beta1_ = beta1;
        cached_beta2_ = beta2;
    }

    double inv_bc1_at(uint16_t tc) const noexcept {
        const size_t idx = std::min<size_t>(tc, kBcCacheSize - 1u);
        return inv_bc1_[idx];
    }

    double inv_bc2_at(uint16_t tc) const noexcept {
        const size_t idx = std::min<size_t>(tc, kBcCacheSize - 1u);
        return inv_bc2_[idx];
    }

    void apply_param_adamw(size_t idx, float g, const TrainConfig& cfg) noexcept {
        if (g == 0.0f) return;

        float lr_scale = 1.0f, clip_mag = 127.0f;
        param_tier(idx, lr_scale, clip_mag);

        const bool no_wd = (idx >= kOffFilmGamma && idx < kOffPatchLut)
                        || (idx >= kOffPatchBiasC && idx < kOffWCornerP)
                        || (idx >= kOffBCornerP && idx < kOffWEdgeP)
                        || (idx >= kOffBEdgeP && idx < kOffWH1)
                        || (idx >= kOffBH1 && idx < kOffWH2)
                        || (idx >= kOffBH2 && idx < kOffWH3)
                        || (idx >= kOffBH3);
        const double wd = no_wd ? 0.0 : static_cast<double>(cfg.weight_decay);

        const double lr_eff = static_cast<double>(cfg.lr) * static_cast<double>(lr_scale);
        double w = static_cast<double>(params_[idx]);

        if (t_[idx] < 65535u) ++t_[idx];
        const uint16_t tc = t_[idx];
        const double m = static_cast<double>(cfg.beta1) * m_[idx] + (1.0 - cfg.beta1) * g;
        const double v = static_cast<double>(cfg.beta2) * v_[idx] + (1.0 - cfg.beta2) * g * g;
        m_[idx] = static_cast<float>(m);
        v_[idx] = static_cast<float>(v);

        const double mhat = m * inv_bc1_at(tc);
        const double vhat = v * inv_bc2_at(tc);
        const double damp = (cfg.count_damp_n0 > 0.0f)
            ? std::min(1.0, std::sqrt(static_cast<double>(tc) / static_cast<double>(cfg.count_damp_n0)))
            : 1.0;
        w -= lr_eff * (damp * (mhat / (std::sqrt(vhat) + cfg.eps)) + wd * w);
        params_[idx] = std::clamp(static_cast<float>(w), -clip_mag, clip_mag);
    }

    static inline uint32_t idx4(const uint8_t* cell, const uint8_t c[4]) noexcept {
        return static_cast<uint32_t>(cell[c[0]])
             + static_cast<uint32_t>(cell[c[1]]) * 3u
             + static_cast<uint32_t>(cell[c[2]]) * 9u
             + static_cast<uint32_t>(cell[c[3]]) * 27u;
    }

    static inline uint32_t idx5(const uint8_t* cell, const uint8_t c[6]) noexcept {
        return static_cast<uint32_t>(cell[c[0]])
             + static_cast<uint32_t>(cell[c[1]]) * 3u
             + static_cast<uint32_t>(cell[c[2]]) * 9u
             + static_cast<uint32_t>(cell[c[3]]) * 27u
             + static_cast<uint32_t>(cell[c[4]]) * 81u;
    }

    static inline uint32_t idx6(const uint8_t* cell, const uint8_t c[6]) noexcept {
        return idx5(cell, c) + static_cast<uint32_t>(cell[c[5]]) * 243u;
    }

    ForwardOut forward_with_cache(uint64_t P, uint64_t O, int ply, bool qat,
                                    ForwardCache& fc) const noexcept {
        const auto& gm  = EvalT::geom();
        const auto& sym = sym_tables();
        fc.ply_c    = std::clamp(ply, 0, kNumPlies - 1);
        fc.eo16_blk = (fc.ply_c / 8) * 2 + (fc.ply_c & 1);

        uint8_t cell[64];
        for (int sq = 0; sq < 64; ++sq) {
            const uint64_t bit = 1ULL << sq;
            cell[sq] = (O & bit) ? 2u : ((P & bit) ? 0u : 1u);
        }

        // --- Module 1: Quadrant-Local + Global Dyadic-FM ---
        double sq_all[kAtomDim]{};
        std::fill_n(fc.s_all, kAtomDim, 0.0);

        for (int k = 0; k < 4; ++k) {
            const uint32_t i0 = sym.corner6_canon[idx6(cell, gm.q_atom_cells[k][0])];
            const uint32_t i1 = idx6(cell, gm.q_atom_cells[k][1]);
            const uint32_t i2 = idx6(cell, gm.q_atom_cells[k][2]);
            const uint32_t i3 = idx6(cell, gm.q_atom_cells[k][3]);
            const uint32_t i4 = idx6(cell, gm.q_atom_cells[k][4]);
            const uint32_t i5 = idx5(cell, gm.q_atom_cells[k][5]);
            const uint32_t i6 = idx6(cell, gm.q_atom_cells[k][6]);
            const uint32_t i7 = idx6(cell, gm.q_atom_cells[k][7]);
            const uint32_t i8 = sym.center5_canon[idx5(cell, gm.q_atom_cells[k][8])];

            fc.q_atom_off[k][0] = kOffCorner6  + static_cast<size_t>(i0) * kAtomDim;
            fc.q_atom_off[k][1] = kOffEdgeOut6 + static_cast<size_t>(i1) * kAtomDim;
            fc.q_atom_off[k][2] = kOffEdgeOut6 + static_cast<size_t>(i2) * kAtomDim;
            fc.q_atom_off[k][3] = kOffEdgeMid6 + static_cast<size_t>(i3) * kAtomDim;
            fc.q_atom_off[k][4] = kOffEdgeMid6 + static_cast<size_t>(i4) * kAtomDim;
            fc.q_atom_off[k][5] = kOffDiag5    + static_cast<size_t>(i5) * kAtomDim;
            fc.q_atom_off[k][6] = kOffSubDiag6 + static_cast<size_t>(i6) * kAtomDim;
            fc.q_atom_off[k][7] = kOffSubDiag6 + static_cast<size_t>(i7) * kAtomDim;
            fc.q_atom_off[k][8] = kOffCenter5  + static_cast<size_t>(i8) * kAtomDim;

            double sk_d[kAtomDim]{};
            double sqk_d[kAtomDim]{};
            for (int a = 0; a < 9; ++a) {
                const size_t base = fc.q_atom_off[k][a];
                for (int d = 0; d < kAtomDim; ++d) {
                    const float v = detail::qat_round_clamp(params_[base + d], -127.0f, 127.0f, qat);
                    sk_d[d]  += static_cast<double>(v);
                    sqk_d[d] += static_cast<double>(v) * static_cast<double>(v);
                }
            }
            for (int d = 0; d < kAtomDim; ++d) {
                fc.sk[k][d]  = sk_d[d];
                fc.s_all[d] += sk_d[d];
                sq_all[d]   += sqk_d[d];
                const double fm = (sk_d[d] * sk_d[d] - sqk_d[d]) / 1024.0;
                fc.q_active[k][d] = (fm > -127.0 && fm < 127.0);
                fc.q_vecs[k][d]   = detail::qat_shift_clamp(fm, -127.0, 127.0, qat);
            }
        }

        for (int d = 0; d < kAtomDim; ++d) {
            const double qs = 0.25 * (fc.q_vecs[0][d] + fc.q_vecs[1][d] + fc.q_vecs[2][d] + fc.q_vecs[3][d]);
            fc.fm_raw_active[0 + d] = (qs > -127.0 && qs < 127.0);
            fc.fm_raw[0 + d]        = detail::qat_shift_clamp(qs, -127.0, 127.0, qat);

            double mx = fc.q_vecs[0][d];
            uint8_t arg = 0;
            for (int k = 1; k < 4; ++k) {
                if (fc.q_vecs[k][d] > mx) {
                    mx = fc.q_vecs[k][d];
                    arg = static_cast<uint8_t>(k);
                }
            }
            fc.q_argmax[d]           = arg;
            fc.fm_raw_active[16 + d] = true;
            fc.fm_raw[16 + d]        = mx;

            const double fg = (fc.s_all[d] * fc.s_all[d] - sq_all[d]) / 4096.0;
            fc.fm_raw_active[32 + d] = (fg > -127.0 && fg < 127.0);
            fc.fm_raw[32 + d]        = detail::qat_shift_clamp(fg, -127.0, 127.0, qat);

            const double eg = fc.s_all[d] / 32.0;
            fc.fm_raw_active[48 + d] = (eg > -127.0 && eg < 127.0);
            fc.fm_raw[48 + d]        = detail::qat_shift_clamp(eg, -127.0, 127.0, qat);
        }

        const size_t fg_off = kOffFilmGamma + static_cast<size_t>(fc.ply_c) * kFmOutDim;
        const size_t fb_off = kOffFilmBeta  + static_cast<size_t>(fc.ply_c) * kFmOutDim;
        for (int c = 0; c < kFmOutDim; ++c) {
            const float gm_v = detail::qat_round_clamp(params_[fg_off + c], -127.0f, 127.0f, qat);
            const float bt_v = detail::qat_round_clamp(params_[fb_off + c], -127.0f, 127.0f, qat);
            const double pt  = detail::qat_floor_only((fc.fm_raw[c] * static_cast<double>(gm_v)) / 64.0, qat);
            const double y   = pt + static_cast<double>(bt_v);
            fc.fm_out_active[c] = (y > -127.0 && y < 127.0);
            fc.head_in[c]       = std::clamp(y, -127.0, 127.0);
        }

        // --- Module 2: L1D-Resident 4-cell LUT Patch-Encoder ---
        auto run_patch_group = [&](int grp, const uint8_t patch_cells[4][4][4], bool is_corner,
                                   size_t pbias_off, size_t wproj_off, size_t bproj_off,
                                   int out_offset) noexcept {
            for (int p = 0; p < 4; ++p) {
                if (is_corner) {
                    const uint32_t i0 = gm.canon_swap12[idx4(cell, patch_cells[p][0])];
                    const uint32_t i1 = idx4(cell, patch_cells[p][1]);
                    const uint32_t i2 = idx4(cell, patch_cells[p][2]);
                    const uint32_t i3 = gm.canon_swap12[idx4(cell, patch_cells[p][3])];
                    fc.patch_lut_off[grp][p][0] = kOffPatchLut + (0u * 81u + i0) * kPatchLutDim;
                    fc.patch_lut_off[grp][p][1] = kOffPatchLut + (1u * 81u + i1) * kPatchLutDim;
                    fc.patch_lut_off[grp][p][2] = kOffPatchLut + (1u * 81u + i2) * kPatchLutDim;
                    fc.patch_lut_off[grp][p][3] = kOffPatchLut + (2u * 81u + i3) * kPatchLutDim;
                } else {
                    const uint32_t i0 = idx4(cell, patch_cells[p][0]);
                    const uint32_t i1 = idx4(cell, patch_cells[p][1]);
                    const uint32_t i2 = idx4(cell, patch_cells[p][2]);
                    const uint32_t i3 = idx4(cell, patch_cells[p][3]);
                    fc.patch_lut_off[grp][p][0] = kOffPatchLut + (3u * 81u + i0) * kPatchLutDim;
                    fc.patch_lut_off[grp][p][1] = kOffPatchLut + (3u * 81u + i1) * kPatchLutDim;
                    fc.patch_lut_off[grp][p][2] = kOffPatchLut + (4u * 81u + i2) * kPatchLutDim;
                    fc.patch_lut_off[grp][p][3] = kOffPatchLut + (4u * 81u + i3) * kPatchLutDim;
                }

                for (int d = 0; d < kPatchLutDim; ++d) {
                    const double t0 = detail::qat_round_clamp(params_[fc.patch_lut_off[grp][p][0] + d], -127.0f, 127.0f, qat);
                    const double t1 = detail::qat_round_clamp(params_[fc.patch_lut_off[grp][p][1] + d], -127.0f, 127.0f, qat);
                    const double t2 = detail::qat_round_clamp(params_[fc.patch_lut_off[grp][p][2] + d], -127.0f, 127.0f, qat);
                    const double t3 = detail::qat_round_clamp(params_[fc.patch_lut_off[grp][p][3] + d], -127.0f, 127.0f, qat);
                    const double pb = detail::qat_round_clamp(params_[pbias_off + d], -511.0f, 511.0f, qat);
                    const double a  = 0.25 * (t0 + t1 + t2 + t3 + pb);
                    fc.patch_a_active[grp][p][d] = (a > 0.0 && a < 127.0);
                    fc.patch_a[grp][p][d]        = detail::qat_shift_clamp(a, 0.0, 127.0, qat);
                    fc.patch_act[grp][p][d]      = detail::qat_floor_only((fc.patch_a[grp][p][d] * fc.patch_a[grp][p][d]) / 128.0, qat);
                }

                for (int o = 0; o < PatchProjDim; ++o) {
                    double acc = static_cast<double>(
                        detail::qat_round_clamp(params_[bproj_off + o], -8192.0f, 8192.0f, qat)
                    );
                    for (int d = 0; d < kPatchLutDim; ++d) {
                        const float wv = detail::qat_round_clamp(
                            params_[wproj_off + eval::sdot_weight_offset(32, o, d)], -127.0f, 127.0f, qat
                        );
                        acc += static_cast<double>(wv) * fc.patch_act[grp][p][d];
                    }
                    const double q = acc / 128.0;
                    fc.patch_q_active[grp][p][o] = (q > -127.0 && q < 127.0);
                    fc.patch_q[grp][p][o]        = detail::qat_shift_clamp(q, -127.0, 127.0, qat);
                }
            }

            for (int o = 0; o < PatchProjDim; ++o) {
                const double s = 0.25 * (fc.patch_q[grp][0][o] + fc.patch_q[grp][1][o]
                                       + fc.patch_q[grp][2][o] + fc.patch_q[grp][3][o]);
                fc.patch_sum_active[grp][o] = (s > -127.0 && s < 127.0);
                fc.head_in[out_offset + o]  = detail::qat_shift_clamp(s, -127.0, 127.0, qat);

                double mx = fc.patch_q[grp][0][o];
                uint8_t arg = 0;
                for (int p = 1; p < 4; ++p) {
                    if (fc.patch_q[grp][p][o] > mx) {
                        mx = fc.patch_q[grp][p][o];
                        arg = static_cast<uint8_t>(p);
                    }
                }
                fc.patch_argmax[grp][o]                   = arg;
                fc.head_in[out_offset + PatchProjDim + o] = mx;
            }
        };

        run_patch_group(0, gm.c_patch_cells, true, kOffPatchBiasC, kOffWCornerP, kOffBCornerP, kFmOutDim);
        run_patch_group(1, gm.e_patch_cells, false, kOffPatchBiasE, kOffWEdgeP,   kOffBEdgeP,   kFmOutDim + 2 * PatchProjDim);

        // Mobility 16 features (fixed inputs w.r.t. trainable parameters)
        int8_t mob[16];
        eval::extract_mobility_features_16_neon(P, O, mob);
        for (int i = 0; i < 16; ++i) {
            fc.head_in[kFmOutDim + kPatchOutDim + i] = static_cast<double>(mob[i]);
        }

        // --- Integrated SDOT MLP Head ---
        const size_t wh1_off = kOffWH1 + static_cast<size_t>(fc.eo16_blk) * (8u * static_cast<size_t>(kHeadInDim / 4) * 16u);
        const size_t bh1_off = kOffBH1 + static_cast<size_t>(fc.ply_c) * 32u;
        for (int j = 0; j < 32; ++j) {
            double acc = static_cast<double>(
                detail::qat_round_clamp(params_[bh1_off + j], -8192.0f, 8192.0f, qat)
            );
            for (int i = 0; i < kHeadInDim; ++i) {
                const float wv = detail::qat_round_clamp(
                    params_[wh1_off + eval::sdot_weight_offset(kHeadInDim, j, i)], -127.0f, 127.0f, qat
                );
                acc += static_cast<double>(wv) * fc.head_in[i];
            }
            const double u = acc / 128.0;
            fc.u1_active[j] = (u > 0.0 && u < 127.0);
            fc.u1[j]        = detail::qat_shift_clamp(u, 0.0, 127.0, qat);
            fc.h1_act[j]    = detail::qat_floor_only((fc.u1[j] * fc.u1[j]) / 128.0, qat);
        }

        const size_t wh2_off = kOffWH2 + static_cast<size_t>(fc.ply_c) * (4u * 8u * 16u);
        const size_t bh2_off = kOffBH2 + static_cast<size_t>(fc.ply_c) * 16u;
        for (int k = 0; k < 16; ++k) {
            double acc = static_cast<double>(
                detail::qat_round_clamp(params_[bh2_off + k], -8192.0f, 8192.0f, qat)
            );
            for (int j = 0; j < 32; ++j) {
                const float wv = detail::qat_round_clamp(
                    params_[wh2_off + eval::sdot_weight_offset(32, k, j)], -127.0f, 127.0f, qat
                );
                acc += static_cast<double>(wv) * fc.h1_act[j];
            }
            const double u = acc / 128.0;
            fc.u2_active[k] = (u > 0.0 && u < 127.0);
            fc.u2[k]        = detail::qat_shift_clamp(u, 0.0, 127.0, qat);
            fc.h2_act[k]    = detail::qat_floor_only((fc.u2[k] * fc.u2[k]) / 128.0, qat);
        }

        const size_t wh3_off = kOffWH3 + static_cast<size_t>(fc.ply_c) * 64u;
        const size_t bh3_off = kOffBH3 + static_cast<size_t>(fc.ply_c) * 4u;
        double h3_out[2]{};
        for (int o = 0; o < 2; ++o) {
            double acc = static_cast<double>(
                detail::qat_round_clamp(params_[bh3_off + o], -8192.0f, 8192.0f, qat)
            );
            for (int k = 0; k < 16; ++k) {
                const float wv = detail::qat_round_clamp(
                    params_[wh3_off + eval::sdot_weight_offset(16, o, k)], -127.0f, 127.0f, qat
                );
                acc += static_cast<double>(wv) * static_cast<double>(fc.h2_act[k]);
            }
            h3_out[o] = acc;
        }

        if (qat) {
            const double sc_units = detail::qat_shift_clamp(
                h3_out[0] / 16.0, -static_cast<double>(SCORE_MAX), static_cast<double>(SCORE_MAX), true
            );
            fc.pred_discs = sc_units / 128.0;
        } else {
            fc.pred_discs = h3_out[0] / 2048.0;
        }
        fc.u_sigma    = h3_out[1];
        return ForwardOut{fc.pred_discs, fc.u_sigma};
    }

    void backward_from_cache(const ForwardCache& fc, double d_pred, double d_u_sig,
                             const TrainConfig& cfg, ThreadWork& tw) const noexcept {
        // Layer 3 (16 -> 2)
        const double d_h3_0 = d_pred / 2048.0;
        const double d_h3_1 = d_u_sig;
        const size_t wh3_off = kOffWH3 + static_cast<size_t>(fc.ply_c) * 64u;
        const size_t bh3_off = kOffBH3 + static_cast<size_t>(fc.ply_c) * 4u;

        tw.grad[bh3_off + 0] += d_h3_0;
        tw.grad[bh3_off + 1] += d_h3_1;

        double d_h2_act[16]{};
        const double trunk_du = d_h3_1 * static_cast<double>(cfg.sigma_trunk_grad_scale);
        for (int k = 0; k < 16; ++k) {
            const size_t i0 = wh3_off + eval::sdot_weight_offset(16, 0, k);
            const size_t i1 = wh3_off + eval::sdot_weight_offset(16, 1, k);
            const float w0 = detail::qat_round_clamp(params_[i0], -127.0f, 127.0f, cfg.qat_enabled);
            const float w1 = detail::qat_round_clamp(params_[i1], -127.0f, 127.0f, cfg.qat_enabled);
            tw.grad[i0] += d_h3_0 * static_cast<double>(fc.h2_act[k]);
            tw.grad[i1] += d_h3_1 * static_cast<double>(fc.h2_act[k]);
            d_h2_act[k] = d_h3_0 * static_cast<double>(w0) + trunk_du * static_cast<double>(w1);
        }

        // Layer 2 (32 -> 16)
        const size_t wh2_off = kOffWH2 + static_cast<size_t>(fc.ply_c) * (4u * 8u * 16u);
        const size_t bh2_off = kOffBH2 + static_cast<size_t>(fc.ply_c) * 16u;
        double d_h1_act[32]{};
        for (int k = 0; k < 16; ++k) {
            if (!fc.u2_active[k]) continue;
            const double d_acc = d_h2_act[k] * (2.0 * static_cast<double>(fc.u2[k]) / 128.0) / 128.0;
            tw.grad[bh2_off + k] += d_acc;
            for (int j = 0; j < 32; ++j) {
                const size_t wi = wh2_off + eval::sdot_weight_offset(32, k, j);
                const float wv = detail::qat_round_clamp(params_[wi], -127.0f, 127.0f, cfg.qat_enabled);
                tw.grad[wi] += d_acc * static_cast<double>(fc.h1_act[j]);
                d_h1_act[j] += d_acc * static_cast<double>(wv);
            }
        }

        // Layer 1 (kHeadInDim -> 32)
        const size_t wh1_off = kOffWH1 + static_cast<size_t>(fc.eo16_blk) * (8u * static_cast<size_t>(kHeadInDim / 4) * 16u);
        const size_t bh1_off = kOffBH1 + static_cast<size_t>(fc.ply_c) * 32u;
        double d_head_in[kHeadInDim]{};
        for (int j = 0; j < 32; ++j) {
            if (!fc.u1_active[j]) continue;
            const double d_acc = d_h1_act[j] * (2.0 * static_cast<double>(fc.u1[j]) / 128.0) / 128.0;
            tw.grad[bh1_off + j] += d_acc;
            for (int i = 0; i < kHeadInDim; ++i) {
                const size_t wi = wh1_off + eval::sdot_weight_offset(kHeadInDim, j, i);
                const float wv = detail::qat_round_clamp(params_[wi], -127.0f, 127.0f, cfg.qat_enabled);
                tw.grad[wi] += d_acc * static_cast<double>(fc.head_in[i]);
                d_head_in[i] += d_acc * static_cast<double>(wv);
            }
        }

        // --- Backward through Module 2: 4-cell LUT Patch-Encoder ---
        auto bwd_patch_group = [&](int grp, size_t pbias_off, size_t wproj_off, size_t bproj_off,
                                   int out_offset) noexcept {
            for (int p = 0; p < 4; ++p) {
                double d_act[kPatchLutDim]{};
                for (int o = 0; o < PatchProjDim; ++o) {
                    double d_q = 0.0;
                    if (fc.patch_sum_active[grp][o]) {
                        d_q += 0.25 * d_head_in[out_offset + o];
                    }
                    if (fc.patch_argmax[grp][o] == static_cast<uint8_t>(p)) {
                        d_q += d_head_in[out_offset + PatchProjDim + o];
                    }
                    if (!fc.patch_q_active[grp][p][o] || d_q == 0.0) continue;

                    const double d_proj = d_q / 128.0;
                    tw.grad[bproj_off + o] += d_proj;
                    for (int d = 0; d < kPatchLutDim; ++d) {
                        const size_t wi = wproj_off + eval::sdot_weight_offset(32, o, d);
                        const float wv = detail::qat_round_clamp(params_[wi], -127.0f, 127.0f, cfg.qat_enabled);
                        tw.grad[wi] += d_proj * static_cast<double>(fc.patch_act[grp][p][d]);
                        d_act[d]    += d_proj * static_cast<double>(wv);
                    }
                }
                for (int d = 0; d < kPatchLutDim; ++d) {
                    if (!fc.patch_a_active[grp][p][d] || d_act[d] == 0.0) continue;
                    const double ds = d_act[d] * (2.0 * static_cast<double>(fc.patch_a[grp][p][d]) / 128.0) * 0.25;
                    tw.grad[pbias_off + d] += ds;
                    tw.grad[fc.patch_lut_off[grp][p][0] + d] += ds;
                    tw.grad[fc.patch_lut_off[grp][p][1] + d] += ds;
                    tw.grad[fc.patch_lut_off[grp][p][2] + d] += ds;
                    tw.grad[fc.patch_lut_off[grp][p][3] + d] += ds;
                }
            }
        };

        bwd_patch_group(0, kOffPatchBiasC, kOffWCornerP, kOffBCornerP, kFmOutDim);
        bwd_patch_group(1, kOffPatchBiasE, kOffWEdgeP,   kOffBEdgeP,   kFmOutDim + 2 * PatchProjDim);

        // --- Backward through Module 1: FiLM + Dyadic-FM ---
        const size_t fg_off = kOffFilmGamma + static_cast<size_t>(fc.ply_c) * kFmOutDim;
        const size_t fb_off = kOffFilmBeta  + static_cast<size_t>(fc.ply_c) * kFmOutDim;
        double d_fm_raw[kFmOutDim]{};
        for (int c = 0; c < kFmOutDim; ++c) {
            if (!fc.fm_out_active[c]) continue;
            const double dy   = d_head_in[c];
            const float  gm_v = detail::qat_round_clamp(params_[fg_off + c], -127.0f, 127.0f, cfg.qat_enabled);
            tw.grad[fg_off + c] += dy * (static_cast<double>(fc.fm_raw[c]) / 64.0);
            tw.grad[fb_off + c] += dy;
            d_fm_raw[c]          = dy * (static_cast<double>(gm_v) / 64.0);
        }

        double d_s_all[kAtomDim]{};
        double d_sq_all[kAtomDim]{};
        for (int d = 0; d < kAtomDim; ++d) {
            if (fc.fm_raw_active[32 + d]) {
                const double d_fg = d_fm_raw[32 + d] / 4096.0;
                d_s_all[d]  += d_fg * (2.0 * static_cast<double>(fc.s_all[d]));
                d_sq_all[d] -= d_fg;
            }
            if (fc.fm_raw_active[48 + d]) {
                d_s_all[d] += d_fm_raw[48 + d] / 32.0;
            }
        }

        for (int k = 0; k < 4; ++k) {
            double d_sk[kAtomDim]{};
            double d_sqk[kAtomDim]{};
            for (int d = 0; d < kAtomDim; ++d) {
                double d_q = 0.0;
                if (fc.fm_raw_active[0 + d]) {
                    d_q += 0.25 * d_fm_raw[0 + d];
                }
                if (fc.q_argmax[d] == static_cast<uint8_t>(k)) {
                    d_q += d_fm_raw[16 + d];
                }
                double d_fm_k = 0.0;
                if (fc.q_active[k][d]) {
                    d_fm_k = d_q / 1024.0;
                }
                d_sk[d]  = d_s_all[d]  + d_fm_k * (2.0 * static_cast<double>(fc.sk[k][d]));
                d_sqk[d] = d_sq_all[d] - d_fm_k;
            }

            for (int a = 0; a < 9; ++a) {
                const size_t base = fc.q_atom_off[k][a];
                for (int d = 0; d < kAtomDim; ++d) {
                    const float v = detail::qat_round_clamp(params_[base + d], -127.0f, 127.0f, cfg.qat_enabled);
                    tw.grad[base + d] += d_sk[d] + d_sqk[d] * (2.0 * static_cast<double>(v));
                }
            }
        }
    }

    void accumulate_sample_grad(const TrainBatchItem& item, const TrainConfig& cfg,
                                double inv_b, ThreadWork& tw) const noexcept {
        ForwardCache fc{};
        const auto fo = forward_with_cache(item.sample.P, item.sample.O, item.sample.ply,
                                           cfg.qat_enabled, fc);

        const auto spec = detail::eval_value_loss_and_grad(item.sample, fo.pred_discs, fo.u_sigma, cfg);
        double d_u = 0.0;
        const double l_sig = spec.use_sigma
            ? detail::sigma_nll_loss_and_grad(fo.u_sigma, fo.pred_discs, spec.target, cfg.sigma_loss_weight, d_u)
            : 0.0;

        double l_bell = 0.0;
        double d_bell_cur = 0.0;
        ForwardCache fc_nxt{};
        double d_bell_nxt = 0.0;
        bool backprop_nxt = false;

        if (spec.use_bellman && cfg.bellman_weight > 0.0f && item.has_next) {
            const auto fo_nxt = forward_with_cache(item.next_sample.P, item.next_sample.O,
                                                   item.next_sample.ply, cfg.qat_enabled, fc_nxt);
            const double sign = ((item.next_sample.flags & FLAG_AFTER_PASS) != 0u) ? 1.0 : -1.0;
            double d_diff = 0.0;
            l_bell = static_cast<double>(cfg.bellman_weight) *
                     detail::huber_loss_and_grad(fo.pred_discs, sign * fo_nxt.pred_discs,
                                                 cfg.huber_delta, d_diff);
            d_bell_cur = static_cast<double>(cfg.bellman_weight) * d_diff;
            d_bell_nxt = -sign * d_bell_cur;
            backprop_nxt = true;
        }

        tw.metrics.value_loss   += spec.l_val * inv_b;
        tw.metrics.sigma_loss   += l_sig * inv_b;
        tw.metrics.bellman_loss += l_bell * inv_b;
        tw.metrics.total_loss   += (spec.l_val + l_sig + l_bell) * inv_b;
        tw.metrics.rmse_discs   += spec.err * spec.err;
        tw.metrics.mae_discs    += std::abs(spec.err);
        if ((item.sample.flags & FLAG_TREESTRAP_NODE) == 0u) {
            tw.metrics.root_rmse_discs += spec.err * spec.err;
            ++tw.metrics.root_count;
        } else {
            ++tw.metrics.ts_count;
            if (spec.d_pred != 0.0) ++tw.metrics.ts_viol_count;
        }

        const double total_d_pred = spec.d_pred + d_bell_cur;
        if (total_d_pred != 0.0 || d_u != 0.0) {
            backward_from_cache(fc, total_d_pred * inv_b, d_u * inv_b, cfg, tw);
        }
        if (backprop_nxt && d_bell_nxt != 0.0) {
            backward_from_cache(fc_nxt, d_bell_nxt * inv_b, 0.0, cfg, tw);
        }
    }

    static SymTables build_sym_tables() noexcept {
        SymTables st{};
        for (int s = 0; s < 729; ++s) {
            int d[6], t = s;
            for (int i = 0; i < 6; ++i) { d[i] = t % 3; t /= 3; }
            const int m = d[0] + d[2] * 3 + d[1] * 9 + d[3] * 27 + d[5] * 81 + d[4] * 243;
            st.corner6_canon[s] = static_cast<uint16_t>(std::min(s, m));
        }
        for (int s = 0; s < 243; ++s) {
            int d[5], t = s;
            for (int i = 0; i < 5; ++i) { d[i] = t % 3; t /= 3; }
            const int m = d[0] + d[2] * 3 + d[1] * 9 + d[3] * 27 + d[4] * 81;
            st.center5_canon[s] = static_cast<uint16_t>(std::min(s, m));
        }
        return st;
    }

    uint64_t step_count_ = 0;
    std::vector<float> params_, m_, v_;
    std::vector<uint16_t> t_;
    std::vector<double> inv_bc1_, inv_bc2_;
    float cached_beta1_ = -1.0f;
    float cached_beta2_ = -1.0f;
    struct CopyResetPool {
        std::unique_ptr<core::LocalTrainerPool> ptr;
        CopyResetPool() = default;
        CopyResetPool(const CopyResetPool&) {}
        CopyResetPool& operator=(const CopyResetPool&) { ptr.reset(); return *this; }
        CopyResetPool(CopyResetPool&&) noexcept = default;
        CopyResetPool& operator=(CopyResetPool&&) noexcept = default;
    };

    void ensure_pool(int active_threads) {
        if (active_threads > 1 && (!pool_.ptr || pool_.ptr->num_threads() != active_threads)) {
            pool_.ptr = std::make_unique<core::LocalTrainerPool>(active_threads);
        }
    }

    std::vector<ThreadWork> work_;
    CopyResetPool pool_;
};

} // namespace p2c::train
