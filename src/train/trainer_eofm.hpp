#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/types.hpp"
#include "eval/eval_common.hpp"
#include "eval/eval_eofm.hpp"
#include "train/quantize.hpp"
#include "train/ring_buffer.hpp"
#include "train/trainer.hpp"

namespace p2c::train {

// -----------------------------------------------------------------------------
// Phase E6-B: EoFmTrainer (A1b_Compact_50 + 22-stage parity-separated trainer)
//   - Stage-Major FP32 canonical weights + Sparse Freq-AdamW
//   - 22-stage ply-dependent Huber/WDL mix, sample precision weighting,
//     6-bucket independent L_slope, sibling pair_rank loss,
//     same-parity adjacent smoothing, Pattern/Channel dropout (Phase 2),
//     Phase 3 unit-slope Huber IRLS + Frozen-Trunk Out-of-Fold Faithful sigma,
//     and EB-shrunk EOFM050 .p2z quantization export + gate verification.
// -----------------------------------------------------------------------------

struct EoFmTrainConfig {
    int      batch_size       = 2048;
    int      pairs_per_step   = 256;
    int      num_threads      = 4;
    int      phase1_epochs    = 3;
    int      phase2_epochs    = 6;
    int      sigma_epochs     = 8;
    float    p1_lr_start      = 0.030f;
    float    p1_lr_end        = 0.005f;
    float    p2_lr_start      = 0.015f;
    float    p2_lr_end        = 0.001f;
    float    p2_lin_lr_ratio  = 0.40f;
    float    beta1            = 0.9f;
    float    beta2            = 0.999f;
    float    eps              = 1e-8f;
    int      min_fm_count     = 10;
    float    pat_dropout      = 0.08f;
    float    dim_dropout      = 0.15f;
    float    smooth_alpha_lin = 0.02f;
    float    smooth_alpha_fm  = 0.04f;
    float    aux_s1_loss_w    = 0.15f;
    float    aux_g2_loss_w    = 0.08f;
    float    pair_loss_w      = 0.80f;
    float    recent_ratio     = 0.0f;
    uint64_t recent_window    = 0ULL;
    bool     fm_enabled       = false;
    bool     apply_dropout    = false;
    float    lr               = 0.030f;
    float    lin_lr_mult      = 1.0f;
    uint64_t seed             = 0xE6B00001ULL;
};

struct EoFmValReport {
    double overall_mae_discs  = 0.0;
    double overall_rmse_discs = 0.0;
    double mid20_30_mae       = 0.0;
    double fork_leaf_rmse     = 0.0;
    double max_slope_err      = 0.0;
    double mean_slope_err     = 0.0;
    double pair_acc           = 0.0;
    std::array<double, 6> bucket_slopes{1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    double composite_score    = 1e9;
};

struct EoFmPipelineReport {
    EoFmValReport phase1_val{};
    EoFmValReport phase2_best_val{};
    double        quant_rms_discs = 0.0;
    double        quant_max_discs = 0.0;
    bool          quant_passed    = false;
    bool          saved           = false;
    uint64_t      train_count     = 0;
    uint64_t      val_count       = 0;
    double        elapsed_sec     = 0.0;
};

class EoFmTrainer {
public:
    using EvalT = eval::EoFmEval;

    static constexpr int kNumPlies    = EvalT::kNumPlies;
    static constexpr int kNumStages   = EvalT::kNumStages;
    static constexpr int kNumTypes    = EvalT::kNumTypes;
    static constexpr int kNumS1Inst   = EvalT::kNumS1Inst;
    static constexpr int kNumS2Inst   = EvalT::kNumS2Inst;
    static constexpr int kNumPatterns = EvalT::kNumPatterns;
    static constexpr int kS1States    = EvalT::kS1States;
    static constexpr int kS2States    = EvalT::kS2States;
    static constexpr int kVmobBins    = EvalT::kVmobBins;
    static constexpr int kVmobStride  = kVmobBins * kVmobBins; // 1024

    struct CanonTables {
        uint32_t num_s1_d4  = 0;
        uint32_t num_s1_gz2 = 0;
        uint32_t num_s2_d4  = 0;

        std::vector<uint32_t> s1_d4_canon;   // [kS1States] -> [0, num_s1_d4)
        std::vector<uint32_t> s1_gz2_canon;  // [kS1States] -> [0, num_s1_gz2)
        std::vector<int8_t>   s1_gz2_sign;   // [kS1States] -> {-1, 0, +1}
        std::vector<uint32_t> s2_d4_canon;   // [kS2States] -> [0, num_s2_d4)
    };

    static const CanonTables& canon_tables() {
        static const CanonTables ct = build_canon_tables();
        return ct;
    }

    explicit EoFmTrainer(uint64_t seed = 0xE6B00001ULL) : seed_(seed) {
        const auto& ct = canon_tables();
        n_s1_d4_  = ct.num_s1_d4;
        n_s1_gz2_ = ct.num_s1_gz2;
        n_s2_d4_  = ct.num_s2_d4;

        const size_t w_sz   = static_cast<size_t>(kNumStages) * n_s1_d4_;
        const size_t fm_sz  = static_cast<size_t>(kNumStages) * n_s1_gz2_ * 6u;
        const size_t gz_sz  = static_cast<size_t>(kNumStages) * n_s1_gz2_;
        const size_t s2_sz  = static_cast<size_t>(kNumStages) * n_s2_d4_;
        const size_t vm_sz  = static_cast<size_t>(kNumStages) * kVmobStride;

        w_.assign(w_sz, 0.0f);     m_w_.assign(w_sz, 0.0f);     v_w_.assign(w_sz, 0.0f);
        e_.assign(fm_sz, 0.0f);    m_e_.assign(fm_sz, 0.0f);    v_e_.assign(fm_sz, 0.0f);
        o_.assign(fm_sz, 0.0f);    m_o_.assign(fm_sz, 0.0f);    v_o_.assign(fm_sz, 0.0f);
        s2_.assign(s2_sz, 0.0f);   m_s2_.assign(s2_sz, 0.0f);   v_s2_.assign(s2_sz, 0.0f);
        vmob_mob_.assign(vm_sz, 0.0f); m_vm_mob_.assign(vm_sz, 0.0f); v_vm_mob_.assign(vm_sz, 0.0f);
        vmob_pot_.assign(vm_sz, 0.0f); m_vm_pot_.assign(vm_sz, 0.0f); v_vm_pot_.assign(vm_sz, 0.0f);
        bias_.assign(kNumStages, 0.0f); m_bias_.assign(kNumStages, 0.0f); v_bias_.assign(kNumStages, 0.0f);
        var_fp_.assign(gz_sz, 1.0f);    m_var_.assign(gz_sz, 0.0f);     v_var_.assign(gz_sz, 0.0f);

        cnt_s1_d4_.assign(w_sz, 0u);
        cnt_s1_gz2_.assign(gz_sz, 0u);
        cnt_s2_d4_.assign(s2_sz, 0u);
    }

    // Set every parameter's count to a uniform baseline (for unit tests / synthetic batches).
    void set_uniform_counts(uint32_t c) {
        std::fill(cnt_s1_d4_.begin(),  cnt_s1_d4_.end(),  c);
        std::fill(cnt_s1_gz2_.begin(), cnt_s1_gz2_.end(), c);
        std::fill(cnt_s2_d4_.begin(),  cnt_s2_d4_.end(),  c);
    }

    void set_cnt_s1_gz2(int st, uint32_t gz2_id, uint32_t c) noexcept {
        cnt_s1_gz2_[static_cast<size_t>(st) * n_s1_gz2_ + gz2_id] = c;
    }

    void init_fm_factors(uint64_t seed, int min_fm_count = 15, double stddev = 0.02) {
        uint64_t st = seed ^ 0xF1F2F3F400000001ULL;
        auto next_u01 = [&]() noexcept -> double {
            uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z ^= (z >> 31);
            return (static_cast<double>(z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        };
        std::fill(e_.begin(), e_.end(), 0.0f);
        std::fill(o_.begin(), o_.end(), 0.0f);
        std::fill(m_e_.begin(), m_e_.end(), 0.0f);
        std::fill(v_e_.begin(), v_e_.end(), 0.0f);
        std::fill(m_o_.begin(), m_o_.end(), 0.0f);
        std::fill(v_o_.begin(), v_o_.end(), 0.0f);

        const size_t tot_gz = static_cast<size_t>(kNumStages) * n_s1_gz2_;
        for (size_t idx = 0; idx < tot_gz; ++idx) {
            if (cnt_s1_gz2_[idx] < static_cast<uint32_t>(min_fm_count)) continue;
            for (int d = 0; d < 6; ++d) {
                // Box-Muller deterministic normal pair
                const double u1 = std::max(1e-12, next_u01());
                const double u2 = next_u01();
                const double r  = stddev * std::sqrt(-2.0 * std::log(u1));
                const double th = 6.283185307179586 * u2;
                e_[idx * 6u + static_cast<size_t>(d)] = static_cast<float>(r * std::cos(th));
                o_[idx * 6u + static_cast<size_t>(d)] = static_cast<float>(r * std::sin(th));
            }
        }
    }

    struct ForwardCache {
        int      st      = 0;
        int      band    = 0;
        int      bucket  = 0;
        uint32_t s1_d4[kNumS1Inst]{};
        uint32_t s1_gz2[kNumS1Inst]{};
        int8_t   s1_sgn[kNumS1Inst]{};
        float    pat_mask[kNumS1Inst]{};
        float    ch_mask[6]{};
        uint32_t s2_d4[kNumS2Inst]{};
        uint32_t vm_mob_idx = 0;
        uint32_t vm_pot_idx = 0;
        double   E[6]{};
        double   O[6]{};
        double   y_s1   = 0.0;
        double   y_g2   = 0.0;
        double   y_full = 0.0;
    };

    struct BandSchedule {
        double w_ply;
        double huber_delta;
        double wdl_tau;
        double wdl_ratio;
        double hub_ratio;
    };

    static constexpr BandSchedule band_schedule(int band) noexcept {
        constexpr double kW[11]   = {0.50, 0.85, 1.10, 1.35, 1.65, 1.85, 2.00, 2.00, 1.60, 1.20, 0.40};
        constexpr double kDel[11] = {10.0,  9.0,  8.0,  7.0,  6.0,  5.5,  5.0,  4.5,  4.0,  3.5,  3.0};
        constexpr double kTau[11] = { 9.5,  8.5,  7.5,  6.5,  5.5,  4.8,  4.2,  3.8,  3.4,  3.0,  2.8};
        constexpr double kWdl[11] = {0.45, 0.45, 0.45, 0.35, 0.35, 0.20, 0.20, 0.20, 0.20, 0.10, 0.10};
        const int b = (band < 0) ? 0 : ((band > 10) ? 10 : band);
        return BandSchedule{kW[b], kDel[b], kTau[b], kWdl[b], 1.0 - kWdl[b]};
    }

    static inline double compute_sample_weight_and_target(const Sample32& s, double& out_target) noexcept {
        const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, kNumPlies - 1);
        const int st  = EvalT::stage_for_ply(ply);
        const auto bs = band_schedule(st >> 1);

        const bool is_exact = ((s.flags & S32_ENDGAME_EXACT) != 0u) || (s.depth_eff >= 64u);
        double w_q = 0.90;
        if (is_exact) {
            w_q = 1.50;
        } else if (s.depth_eff >= 10u) {
            w_q = 1.20;
        } else if (s.depth_eff <= 6u) {
            if (ply < 24)                  w_q = 0.80;
            else if (ply >= 30 && ply <= 40) w_q = 0.40;
            else                           w_q = 0.55;
        }
        if ((s.flags & (S32_IS_LEAF_RESEARCH | S32_IS_FORK | S32_PAIR_SECOND)) != 0u) {
            w_q *= 1.35;
        }

        const double td_d   = q8_to_discs(s.td_anchor_q8);
        const double leaf_d = q8_to_discs(s.leaf_val_q8);
        if (is_exact) {
            out_target = td_d;
        } else if ((s.flags & (S32_IS_LEAF_RESEARCH | S32_OFFPOLICY_TRUNC)) != 0u) {
            out_target = leaf_d;
        } else if (ply >= 24 && ply <= 39 && s.depth_eff >= 10u) {
            out_target = 0.25 * td_d + 0.75 * leaf_d;
        } else {
            const double lam = static_cast<double>(s.lambda_q8) / 255.0;
            out_target = (1.0 - lam) * td_d + lam * leaf_d;
        }

        return (static_cast<double>(s.weight_q8) / 256.0) * bs.w_ply * w_q;
    }

    ForwardCache forward_fp32(uint64_t P, uint64_t O, int ply,
                              const EoFmTrainConfig& cfg,
                              uint64_t dropout_seed = 0ULL) const noexcept {
        ForwardCache fc{};
        const int ply_c = std::clamp(ply, 0, kNumPlies - 1);
        fc.st     = EvalT::stage_for_ply(ply_c);
        fc.band   = fc.st >> 1;
        fc.bucket = std::clamp(ply_c / 10, 0, 5);

        const auto& tbl = EvalT::tables();
        const auto& ct  = canon_tables();

        uint8_t trit[64];
        for (int sq = 0; sq < 64; ++sq) {
            const uint64_t bit = 1ULL << sq;
            trit[sq] = (O & bit) ? 2u : ((P & bit) ? 0u : 1u);
        }

        const size_t w_base  = static_cast<size_t>(fc.st) * n_s1_d4_;
        const size_t gz_base = static_cast<size_t>(fc.st) * n_s1_gz2_;
        double lin_s1 = static_cast<double>(bias_[static_cast<size_t>(fc.st)]);

        for (int p = 0; p < kNumS1Inst; ++p) {
            const auto& ps = tbl.pats[static_cast<size_t>(p)];
            uint32_t raw_idx = 0;
            uint32_t mul = 1;
            for (int i = 0; i < ps.num_cells; ++i) {
                raw_idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                mul *= 3u;
            }
            const uint32_t goff = ps.table_offset + raw_idx;
            const uint32_t d4c  = ct.s1_d4_canon[goff];
            const uint32_t gzc  = ct.s1_gz2_canon[goff];
            fc.s1_d4[p]  = d4c;
            fc.s1_gz2[p] = gzc;
            fc.s1_sgn[p] = ct.s1_gz2_sign[goff];
            lin_s1 += static_cast<double>(w_[w_base + d4c]);
        }

        auto next_drop_rng = [](uint64_t& st) noexcept -> uint64_t {
            uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        uint64_t rng = dropout_seed ^ 0xD2090123456789ABULL;

        double fm_val = 0.0;
        if (cfg.fm_enabled) {
            const float pat_keep_inv = (cfg.apply_dropout && cfg.pat_dropout > 0.0f && cfg.pat_dropout < 1.0f)
                ? (1.0f / (1.0f - cfg.pat_dropout))
                : 1.0f;
            const float dim_keep_inv = (cfg.apply_dropout && cfg.dim_dropout > 0.0f && cfg.dim_dropout < 1.0f)
                ? (1.0f / (1.0f - cfg.dim_dropout))
                : 1.0f;
            const uint64_t pat_thresh = static_cast<uint64_t>(std::clamp(cfg.pat_dropout, 0.0f, 0.99f) * 10000.0f);
            const uint64_t dim_thresh = static_cast<uint64_t>(std::clamp(cfg.dim_dropout, 0.0f, 0.99f) * 10000.0f);

            double self_sum[6]{};
            for (int p = 0; p < kNumS1Inst; ++p) {
                const uint32_t gzc = fc.s1_gz2[p];
                if (cnt_s1_gz2_[gz_base + gzc] < static_cast<uint32_t>(cfg.min_fm_count)) {
                    fc.pat_mask[p] = 0.0f;
                    continue;
                }
                float mk = 1.0f;
                if (cfg.apply_dropout && pat_thresh > 0ULL) {
                    mk = ((next_drop_rng(rng) % 10000ULL) < pat_thresh) ? 0.0f : pat_keep_inv;
                }
                fc.pat_mask[p] = mk;
                if (mk == 0.0f) continue;

                const size_t eo_off  = (gz_base + gzc) * 6u;
                const double sgn     = static_cast<double>(fc.s1_sgn[p]);
                const double mk_d    = static_cast<double>(mk);
                const double mk_sgn  = mk_d * sgn;
                const double mk2_sgn = mk_d * mk_sgn;
                for (int d = 0; d < 6; ++d) {
                    const double ev = static_cast<double>(e_[eo_off + static_cast<size_t>(d)]);
                    const double ov = static_cast<double>(o_[eo_off + static_cast<size_t>(d)]);
                    fc.E[d]     += mk_d * ev;
                    fc.O[d]     += mk_sgn * ov;
                    self_sum[d] += mk2_sgn * ev * ov;
                }
            }

            for (int d = 0; d < 6; ++d) {
                float cm = 1.0f;
                if (cfg.apply_dropout && dim_thresh > 0ULL) {
                    cm = ((next_drop_rng(rng) % 10000ULL) < dim_thresh) ? 0.0f : dim_keep_inv;
                }
                fc.ch_mask[d] = cm;
                fm_val += static_cast<double>(cm) * (fc.E[d] * fc.O[d] - self_sum[d]);
            }
        }
        fc.y_s1 = lin_s1 + fm_val;

        constexpr uint64_t kCornerMask = 0x8100000000000081ULL;
        const uint64_t mP   = bb::get_moves(P, O);
        const uint64_t mO   = bb::get_moves(O, P);
        const uint64_t E_bb = ~(P | O);
        const uint64_t potP = eval::dilate8(O) & E_bb;
        const uint64_t potO = eval::dilate8(P) & E_bb;
        const int idx_mP = std::min(bb::popcount(mP), 31);
        const int idx_mO = std::min(bb::popcount(mO), 31);
        const int idx_pP = std::min(bb::popcount(potP) + bb::popcount(mP & kCornerMask) * 2, 31);
        const int idx_pO = std::min(bb::popcount(potO) + bb::popcount(mO & kCornerMask) * 2, 31);
        fc.vm_mob_idx = static_cast<uint32_t>(idx_mP * kVmobBins + idx_mO);
        fc.vm_pot_idx = static_cast<uint32_t>(idx_pP * kVmobBins + idx_pO);

        const size_t vm_base = static_cast<size_t>(fc.st) * kVmobStride;
        fc.y_g2 = fc.y_s1
                + static_cast<double>(vmob_mob_[vm_base + fc.vm_mob_idx])
                + static_cast<double>(vmob_pot_[vm_base + fc.vm_pot_idx]);

        const size_t s2_base = static_cast<size_t>(fc.st) * n_s2_d4_;
        double s2_sum = 0.0;
        for (int p = 0; p < kNumS2Inst; ++p) {
            const auto& ps = tbl.pats[static_cast<size_t>(kNumS1Inst + p)];
            uint32_t raw_idx = 0;
            uint32_t mul = 1;
            for (int i = 0; i < ps.num_cells; ++i) {
                raw_idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                mul *= 3u;
            }
            const uint32_t d4c = ct.s2_d4_canon[ps.table_offset + raw_idx];
            fc.s2_d4[p] = d4c;
            s2_sum += static_cast<double>(s2_[s2_base + d4c]);
        }
        fc.y_full = fc.y_g2 + s2_sum;
        return fc;
    }

    struct SparseKV {
        uint32_t key;
        float    val;
    };

    struct ThreadGrad {
        std::vector<SparseKV> g_w;      // key = st * n_s1_d4_ + id
        std::vector<SparseKV> g_e;      // key = (st * n_s1_gz2_ + id) * 6 + d
        std::vector<SparseKV> g_o;      // key = (st * n_s1_gz2_ + id) * 6 + d
        std::vector<SparseKV> g_s2;     // key = st * n_s2_d4_ + id
        std::vector<SparseKV> g_vm_mob; // key = st * 1024 + id
        std::vector<SparseKV> g_vm_pot; // key = st * 1024 + id
        std::array<double, kNumStages> g_bias{};
        BatchMetrics metrics{};

        struct CachedItem {
            ForwardCache fc;
            double       target   = 0.0;
            double       w_total  = 0.0;
            double       d_pred   = 0.0; // gradient wrt y_full excluding L_slope
            double       d_s1     = 0.0; // gradient wrt y_s1 from Stage-1 auxiliary Huber
            double       d_g2     = 0.0; // gradient wrt y_g2 from Gate-2 auxiliary Huber
            double       g_slope  = 0.0;
            bool         is_slope = false;
        };
        std::vector<CachedItem> cache;

        void clear() {
            g_w.clear();
            g_e.clear();
            g_o.clear();
            g_s2.clear();
            g_vm_mob.clear();
            g_vm_pot.clear();
            g_bias.fill(0.0);
            metrics = BatchMetrics{};
            cache.clear();
        }
    };

    double evaluate_loss(const std::vector<Sample32>& batch,
                         const EoFmTrainConfig& cfg,
                         const std::vector<Sample32Pair>* pair_batch = nullptr,
                         uint64_t step_seed = 0ULL) const {
        double total = 0.0;
        const size_t B = batch.size();
        if (B > 0u) {
            const double inv_b = 1.0 / static_cast<double>(B);
            struct BucketStats {
                double sum_v = 0.0, sum_y = 0.0;
                std::vector<std::pair<double, double>> vy;
            };
            std::array<BucketStats, 6> bstats{};
            for (size_t i = 0; i < B; ++i) {
                const Sample32& s = batch[i];
                if (s.weight_q8 == 0u) continue;
                const uint64_t ds = step_seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL);
                const ForwardCache fc = forward_fp32(s.P, s.O, static_cast<int>(s.ply), cfg, ds);
                double target = 0.0;
                const double w_tot = compute_sample_weight_and_target(s, target);
                const auto bs = band_schedule(fc.band);
                double d_hub = 0.0;
                const double l_hub = detail::huber_loss_and_grad(fc.y_full, target, bs.huber_delta, d_hub);
                const double a = fc.y_full / bs.wdl_tau;
                const double b = target / bs.wdl_tau;
                const double p_y = detail::stable_sigmoid(b);
                const double l_wdl = (bs.wdl_tau * bs.wdl_tau)
                                   * (detail::stable_softplus(a) - detail::stable_softplus(b) - p_y * (a - b));
                double l_aux = 0.0;
                if (cfg.aux_s1_loss_w > 0.0f) {
                    double d_s1h = 0.0;
                    l_aux += static_cast<double>(cfg.aux_s1_loss_w)
                           * detail::huber_loss_and_grad(fc.y_s1, target, bs.huber_delta, d_s1h);
                }
                if (cfg.aux_g2_loss_w > 0.0f) {
                    double d_g2h = 0.0;
                    l_aux += static_cast<double>(cfg.aux_g2_loss_w)
                           * detail::huber_loss_and_grad(fc.y_g2, target, bs.huber_delta, d_g2h);
                }
                total += inv_b * w_tot * (bs.hub_ratio * l_hub + bs.wdl_ratio * l_wdl + l_aux);

                if ((s.flags & S32_IS_LEAF_RESEARCH) == 0u) {
                    auto& bk = bstats[static_cast<size_t>(fc.bucket)];
                    bk.sum_v += fc.y_full;
                    bk.sum_y += target;
                    bk.vy.emplace_back(fc.y_full, target);
                }
            }
            constexpr double kLamSlope[6] = {0.06, 0.06, 0.15, 0.15, 0.15, 0.06};
            for (int bk_i = 0; bk_i < 6; ++bk_i) {
                const auto& bk = bstats[static_cast<size_t>(bk_i)];
                if (bk.vy.size() < 24u) continue;
                const double nrd = static_cast<double>(bk.vy.size());
                const double vb = bk.sum_v / nrd, yb = bk.sum_y / nrd;
                double sc = 0.0, sv2 = 0.0;
                for (const auto& [v, y] : bk.vy) {
                    sc  += (v - vb) * (y - yb);
                    sv2 += (v - vb) * (v - vb);
                }
                const double S = (sc / nrd) / ((sv2 / nrd) + 1.0);
                total += kLamSlope[bk_i] * (S - 1.0) * (S - 1.0);
            }
        }
        if (pair_batch != nullptr && !pair_batch->empty() && cfg.pair_loss_w > 0.0f) {
            const double inv_p = 1.0 / static_cast<double>(pair_batch->size());
            TrainConfig pcfg{};
            pcfg.pair_loss_weight  = cfg.pair_loss_w;
            pcfg.pair_huber_coeff  = 0.35f;
            pcfg.pair_rank_coeff   = 0.25f;
            pcfg.pair_margin_kappa = 0.50f;
            pcfg.pair_rank_tau     = 2.0f;
            pcfg.pair_min_diff     = 0.5f;
            pcfg.pair_max_diff     = 8.0f;
            for (size_t i = 0; i < pair_batch->size(); ++i) {
                const auto& pr = (*pair_batch)[i];
                const uint64_t ds1 = step_seed ^ ((static_cast<uint64_t>(i) * 2ULL + 0xA0000001ULL) * 0x9E3779B97F4A7C15ULL);
                const uint64_t ds2 = step_seed ^ ((static_cast<uint64_t>(i) * 2ULL + 0xA0000002ULL) * 0x9E3779B97F4A7C15ULL);
                const ForwardCache f1 = forward_fp32(pr.first.P, pr.first.O, static_cast<int>(pr.first.ply), cfg, ds1);
                const ForwardCache f2 = forward_fp32(pr.second.P, pr.second.O, static_cast<int>(pr.second.ply), cfg, ds2);
                const auto ps = detail::eval_pair_rank_loss_and_grad(pr.first, pr.second, f1.y_full, f2.y_full, pcfg);
                if (ps.valid) {
                    const int ply_p = std::clamp<int>(static_cast<int>(pr.first.ply), 0, 59);
                    const double mult = (ply_p >= 24 && ply_p <= 44) ? 1.5 : 1.0;
                    total += inv_p * mult * ps.loss;
                }
            }
        }
        return total;
    }

    BatchMetrics train_step(const std::vector<Sample32>& batch,
                            const EoFmTrainConfig& cfg,
                            const std::vector<Sample32Pair>* pair_batch = nullptr,
                            uint64_t step_seed = 0ULL) {
        const size_t B = batch.size();
        const size_t P = (pair_batch && cfg.pair_loss_w > 0.0f) ? pair_batch->size() : 0u;
        if (B == 0u && P == 0u) return BatchMetrics{};

        const int nthreads = std::max(1, cfg.num_threads);
        const int active_threads = std::min<int>(nthreads, static_cast<int>(std::max(B, P)));
        ensure_workspace(active_threads);

        // Phase A: Forward + cache per thread (with deterministic per-index dropout seed)
        auto run_fwd = [&](int tid) {
            auto& tw = work_[static_cast<size_t>(tid)];
            tw.clear();
            if (B > 0u) {
                const size_t beg = (B * static_cast<size_t>(tid)) / static_cast<size_t>(active_threads);
                const size_t end = (B * static_cast<size_t>(tid + 1)) / static_cast<size_t>(active_threads);
                const double inv_b = 1.0 / static_cast<double>(B);
                tw.cache.resize(end - beg);
                for (size_t i = beg; i < end; ++i) {
                    const Sample32& s = batch[i];
                    auto& item = tw.cache[i - beg];
                    if (s.weight_q8 == 0u) {
                        item.w_total = 0.0;
                        continue;
                    }
                    const uint64_t ds = step_seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL);
                    item.fc = forward_fp32(s.P, s.O, static_cast<int>(s.ply), cfg, ds);
                    item.w_total = compute_sample_weight_and_target(s, item.target);
                    const auto bs = band_schedule(item.fc.band);

                    double d_hub = 0.0;
                    const double l_hub = detail::huber_loss_and_grad(item.fc.y_full, item.target, bs.huber_delta, d_hub);
                    const double a = item.fc.y_full / bs.wdl_tau;
                    const double b = item.target / bs.wdl_tau;
                    const double p_v = detail::stable_sigmoid(a);
                    const double p_y = detail::stable_sigmoid(b);
                    const double l_wdl = (bs.wdl_tau * bs.wdl_tau)
                                       * (detail::stable_softplus(a) - detail::stable_softplus(b) - p_y * (a - b));
                    const double d_wdl = bs.wdl_tau * (p_v - p_y);

                    double l_aux = 0.0;
                    double d_s1h = 0.0;
                    double d_g2h = 0.0;
                    if (cfg.aux_s1_loss_w > 0.0f) {
                        l_aux += static_cast<double>(cfg.aux_s1_loss_w)
                               * detail::huber_loss_and_grad(item.fc.y_s1, item.target, bs.huber_delta, d_s1h);
                    }
                    if (cfg.aux_g2_loss_w > 0.0f) {
                        l_aux += static_cast<double>(cfg.aux_g2_loss_w)
                               * detail::huber_loss_and_grad(item.fc.y_g2, item.target, bs.huber_delta, d_g2h);
                    }

                    const double l_val = item.w_total * (bs.hub_ratio * l_hub + bs.wdl_ratio * l_wdl + l_aux);
                    item.d_pred = inv_b * item.w_total * (bs.hub_ratio * d_hub + bs.wdl_ratio * d_wdl);
                    item.d_s1   = inv_b * item.w_total * static_cast<double>(cfg.aux_s1_loss_w) * d_s1h;
                    item.d_g2   = inv_b * item.w_total * static_cast<double>(cfg.aux_g2_loss_w) * d_g2h;
                    item.is_slope = ((s.flags & S32_IS_LEAF_RESEARCH) == 0u);

                    const double err = item.fc.y_full - item.target;
                    tw.metrics.value_loss += inv_b * l_val;
                    tw.metrics.total_loss += inv_b * l_val;
                    tw.metrics.rmse_discs += err * err;
                    tw.metrics.mae_discs  += std::abs(err);
                    if (item.is_slope) {
                        tw.metrics.root_rmse_discs += err * err;
                        ++tw.metrics.root_count;
                    } else {
                        tw.metrics.leaf_rmse_discs += err * err;
                        ++tw.metrics.leaf_count;
                    }
                }
            }
        };

        if (active_threads == 1) {
            run_fwd(0);
        } else {
            std::vector<std::thread> ths;
            ths.reserve(static_cast<size_t>(active_threads));
            for (int t = 0; t < active_threads; ++t) ths.emplace_back(run_fwd, t);
            for (auto& th : ths) th.join();
        }

        // Phase B: 6-bucket independent covariance L_slope barrier
        double slope_loss_sum = 0.0;
        double slope_mean = 0.0;
        int slope_active_bk = 0;
        if (B > 0u) {
            constexpr double kLamSlope[6] = {0.06, 0.06, 0.15, 0.15, 0.15, 0.06};
            std::array<double, 6> sum_v{}, sum_y{};
            std::array<size_t, 6> cnt_b{};
            for (int t = 0; t < active_threads; ++t) {
                for (const auto& it : work_[static_cast<size_t>(t)].cache) {
                    if (!it.is_slope || it.w_total <= 0.0) continue;
                    const size_t bk = static_cast<size_t>(it.fc.bucket);
                    sum_v[bk] += it.fc.y_full;
                    sum_y[bk] += it.target;
                    ++cnt_b[bk];
                }
            }
            std::array<double, 6> v_bar{}, y_bar{}, S_b{}, D_b{};
            for (int bk = 0; bk < 6; ++bk) {
                if (cnt_b[bk] < 24u) continue;
                const double nrd = static_cast<double>(cnt_b[bk]);
                v_bar[bk] = sum_v[bk] / nrd;
                y_bar[bk] = sum_y[bk] / nrd;
            }
            std::array<double, 6> sum_c{}, sum_v2{};
            for (int t = 0; t < active_threads; ++t) {
                for (const auto& it : work_[static_cast<size_t>(t)].cache) {
                    if (!it.is_slope || it.w_total <= 0.0) continue;
                    const size_t bk = static_cast<size_t>(it.fc.bucket);
                    if (cnt_b[bk] < 24u) continue;
                    const double dv = it.fc.y_full - v_bar[bk];
                    const double dy = it.target - y_bar[bk];
                    sum_c[bk]  += dv * dy;
                    sum_v2[bk] += dv * dv;
                }
            }
            std::array<double, 6> coeff{};
            for (int bk = 0; bk < 6; ++bk) {
                if (cnt_b[bk] < 24u) continue;
                const double nrd = static_cast<double>(cnt_b[bk]);
                const double C   = sum_c[bk] / nrd;
                const double V   = sum_v2[bk] / nrd;
                D_b[bk]          = V + 1.0;
                S_b[bk]          = C / D_b[bk];
                slope_loss_sum  += kLamSlope[bk] * (S_b[bk] - 1.0) * (S_b[bk] - 1.0);
                coeff[bk]        = (2.0 * kLamSlope[bk] * (S_b[bk] - 1.0)) / (nrd * D_b[bk]);
                slope_mean      += S_b[bk];
                ++slope_active_bk;
            }
            for (int t = 0; t < active_threads; ++t) {
                for (auto& it : work_[static_cast<size_t>(t)].cache) {
                    if (!it.is_slope || it.w_total <= 0.0) continue;
                    const size_t bk = static_cast<size_t>(it.fc.bucket);
                    if (cnt_b[bk] < 24u) continue;
                    it.g_slope = coeff[bk] * ((it.target - y_bar[bk]) - 2.0 * S_b[bk] * (it.fc.y_full - v_bar[bk]));
                }
            }
        }

        // Phase C: Backward per thread (cached singles + pairs)
        auto run_bwd = [&](int tid) {
            auto& tw = work_[static_cast<size_t>(tid)];
            for (const auto& it : tw.cache) {
                if (it.w_total <= 0.0) continue;
                const double g = it.d_pred + it.g_slope;
                if (g != 0.0 || it.d_g2 != 0.0 || it.d_s1 != 0.0) {
                    backward_from_cache(it.fc, g, cfg, tw, it.d_g2, it.d_s1);
                }
            }
            if (P > 0u) {
                auto& ptw = pair_work_[static_cast<size_t>(tid)];
                ptw.clear();
                const size_t pbeg = (P * static_cast<size_t>(tid)) / static_cast<size_t>(active_threads);
                const size_t pend = (P * static_cast<size_t>(tid + 1)) / static_cast<size_t>(active_threads);
                const double inv_p = 1.0 / static_cast<double>(P);
                TrainConfig pcfg{};
                pcfg.pair_loss_weight  = cfg.pair_loss_w;
                pcfg.pair_huber_coeff  = 0.35f;
                pcfg.pair_rank_coeff   = 0.25f;
                pcfg.pair_margin_kappa = 0.50f;
                pcfg.pair_rank_tau     = 2.0f;
                pcfg.pair_min_diff     = 0.5f;
                pcfg.pair_max_diff     = 8.0f;
                for (size_t i = pbeg; i < pend; ++i) {
                    const auto& pr = (*pair_batch)[i];
                    const uint64_t ds1 = step_seed ^ ((static_cast<uint64_t>(i) * 2ULL + 0xA0000001ULL) * 0x9E3779B97F4A7C15ULL);
                    const uint64_t ds2 = step_seed ^ ((static_cast<uint64_t>(i) * 2ULL + 0xA0000002ULL) * 0x9E3779B97F4A7C15ULL);
                    const ForwardCache f1 = forward_fp32(pr.first.P, pr.first.O, static_cast<int>(pr.first.ply), cfg, ds1);
                    const ForwardCache f2 = forward_fp32(pr.second.P, pr.second.O, static_cast<int>(pr.second.ply), cfg, ds2);
                    const auto ps = detail::eval_pair_rank_loss_and_grad(pr.first, pr.second, f1.y_full, f2.y_full, pcfg);
                    if (!ps.valid) continue;
                    const int ply_p = std::clamp<int>(static_cast<int>(pr.first.ply), 0, 59);
                    const double mult = (ply_p >= 24 && ply_p <= 44) ? 1.5 : 1.0;
                    const double s = inv_p * mult;
                    ptw.metrics.pair_loss  += s * ps.loss;
                    ptw.metrics.total_loss += s * ps.loss;
                    ptw.metrics.pair_rank_acc += ps.correct ? 1.0 : 0.0;
                    ++ptw.metrics.pair_count;
                    backward_from_cache(f1, s * ps.dv1, cfg, ptw);
                    backward_from_cache(f2, s * ps.dv2, cfg, ptw);
                }
            }
        };

        if (active_threads == 1) {
            run_bwd(0);
        } else {
            std::vector<std::thread> ths;
            ths.reserve(static_cast<size_t>(active_threads));
            for (int t = 0; t < active_threads; ++t) ths.emplace_back(run_bwd, t);
            for (auto& th : ths) th.join();
        }

        BatchMetrics metrics{};
        metrics.slope_loss  = slope_loss_sum;
        metrics.batch_slope = (slope_active_bk > 0) ? (slope_mean / static_cast<double>(slope_active_bk)) : 1.0;
        metrics.total_loss  += slope_loss_sum;
        for (int t = 0; t < active_threads; ++t) {
            const auto& m = work_[static_cast<size_t>(t)].metrics;
            metrics.total_loss      += m.total_loss;
            metrics.value_loss      += m.value_loss;
            metrics.rmse_discs      += m.rmse_discs;
            metrics.mae_discs       += m.mae_discs;
            metrics.root_rmse_discs += m.root_rmse_discs;
            metrics.leaf_rmse_discs += m.leaf_rmse_discs;
            metrics.root_count      += m.root_count;
            metrics.leaf_count      += m.leaf_count;
            if (P > 0u) {
                const auto& pm = pair_work_[static_cast<size_t>(t)].metrics;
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

        apply_sharded_updates(active_threads, cfg, P > 0u);
        return metrics;
    }

    struct FullGrad {
        std::vector<double> w;
        std::vector<double> e;
        std::vector<double> o;
        std::vector<double> s2;
        std::vector<double> vmob_mob;
        std::vector<double> vmob_pot;
        std::vector<double> bias;
    };

    FullGrad compute_analytical_gradients(const std::vector<Sample32>& batch,
                                          const EoFmTrainConfig& cfg,
                                          const std::vector<Sample32Pair>* pair_batch = nullptr,
                                          uint64_t step_seed = 0ULL) {
        ensure_workspace(1);
        auto& tw = work_[0];
        tw.clear();
        const size_t B = batch.size();
        if (B > 0u) {
            const double inv_b = 1.0 / static_cast<double>(B);
            tw.cache.resize(B);
            for (size_t i = 0; i < B; ++i) {
                const Sample32& s = batch[i];
                auto& it = tw.cache[i];
                if (s.weight_q8 == 0u) continue;
                const uint64_t ds = step_seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL);
                it.fc = forward_fp32(s.P, s.O, static_cast<int>(s.ply), cfg, ds);
                it.w_total = compute_sample_weight_and_target(s, it.target);
                const auto bs = band_schedule(it.fc.band);
                double d_hub = 0.0;
                (void)detail::huber_loss_and_grad(it.fc.y_full, it.target, bs.huber_delta, d_hub);
                const double p_v = detail::stable_sigmoid(it.fc.y_full / bs.wdl_tau);
                const double p_y = detail::stable_sigmoid(it.target / bs.wdl_tau);
                const double d_wdl = bs.wdl_tau * (p_v - p_y);
                double d_s1h = 0.0;
                double d_g2h = 0.0;
                if (cfg.aux_s1_loss_w > 0.0f) {
                    (void)detail::huber_loss_and_grad(it.fc.y_s1, it.target, bs.huber_delta, d_s1h);
                }
                if (cfg.aux_g2_loss_w > 0.0f) {
                    (void)detail::huber_loss_and_grad(it.fc.y_g2, it.target, bs.huber_delta, d_g2h);
                }
                it.d_pred = inv_b * it.w_total * (bs.hub_ratio * d_hub + bs.wdl_ratio * d_wdl);
                it.d_s1   = inv_b * it.w_total * static_cast<double>(cfg.aux_s1_loss_w) * d_s1h;
                it.d_g2   = inv_b * it.w_total * static_cast<double>(cfg.aux_g2_loss_w) * d_g2h;
                it.is_slope = ((s.flags & S32_IS_LEAF_RESEARCH) == 0u);
            }
            constexpr double kLamSlope[6] = {0.06, 0.06, 0.15, 0.15, 0.15, 0.06};
            std::array<double, 6> sum_v{}, sum_y{};
            std::array<size_t, 6> cnt_b{};
            for (const auto& it : tw.cache) {
                if (!it.is_slope || it.w_total <= 0.0) continue;
                const size_t bk = static_cast<size_t>(it.fc.bucket);
                sum_v[bk] += it.fc.y_full;
                sum_y[bk] += it.target;
                ++cnt_b[bk];
            }
            std::array<double, 6> v_bar{}, y_bar{}, sum_c{}, sum_v2{};
            for (int bk = 0; bk < 6; ++bk) {
                if (cnt_b[bk] < 24u) continue;
                v_bar[bk] = sum_v[bk] / static_cast<double>(cnt_b[bk]);
                y_bar[bk] = sum_y[bk] / static_cast<double>(cnt_b[bk]);
            }
            for (const auto& it : tw.cache) {
                if (!it.is_slope || it.w_total <= 0.0) continue;
                const size_t bk = static_cast<size_t>(it.fc.bucket);
                if (cnt_b[bk] < 24u) continue;
                sum_c[bk]  += (it.fc.y_full - v_bar[bk]) * (it.target - y_bar[bk]);
                sum_v2[bk] += (it.fc.y_full - v_bar[bk]) * (it.fc.y_full - v_bar[bk]);
            }
            std::array<double, 6> S_b{}, coeff{};
            for (int bk = 0; bk < 6; ++bk) {
                if (cnt_b[bk] < 24u) continue;
                const double nrd = static_cast<double>(cnt_b[bk]);
                const double D = (sum_v2[bk] / nrd) + 1.0;
                S_b[bk] = (sum_c[bk] / nrd) / D;
                coeff[bk] = (2.0 * kLamSlope[bk] * (S_b[bk] - 1.0)) / (nrd * D);
            }
            for (auto& it : tw.cache) {
                if (it.w_total <= 0.0) continue;
                const size_t bk = static_cast<size_t>(it.fc.bucket);
                const double gs = (it.is_slope && cnt_b[bk] >= 24u)
                    ? coeff[bk] * ((it.target - y_bar[bk]) - 2.0 * S_b[bk] * (it.fc.y_full - v_bar[bk]))
                    : 0.0;
                backward_from_cache(it.fc, it.d_pred + gs, cfg, tw, it.d_g2, it.d_s1);
            }
        }
        if (pair_batch != nullptr && !pair_batch->empty() && cfg.pair_loss_w > 0.0f) {
            const double inv_p = 1.0 / static_cast<double>(pair_batch->size());
            TrainConfig pcfg{};
            pcfg.pair_loss_weight = cfg.pair_loss_w;
            pcfg.pair_huber_coeff = 0.35f; pcfg.pair_rank_coeff = 0.25f;
            pcfg.pair_margin_kappa = 0.50f; pcfg.pair_rank_tau = 2.0f;
            pcfg.pair_min_diff = 0.5f; pcfg.pair_max_diff = 8.0f;
            for (size_t i = 0; i < pair_batch->size(); ++i) {
                const auto& pr = (*pair_batch)[i];
                const uint64_t ds1 = step_seed ^ ((static_cast<uint64_t>(i) * 2ULL + 0xA0000001ULL) * 0x9E3779B97F4A7C15ULL);
                const uint64_t ds2 = step_seed ^ ((static_cast<uint64_t>(i) * 2ULL + 0xA0000002ULL) * 0x9E3779B97F4A7C15ULL);
                const ForwardCache f1 = forward_fp32(pr.first.P, pr.first.O, static_cast<int>(pr.first.ply), cfg, ds1);
                const ForwardCache f2 = forward_fp32(pr.second.P, pr.second.O, static_cast<int>(pr.second.ply), cfg, ds2);
                const auto ps = detail::eval_pair_rank_loss_and_grad(pr.first, pr.second, f1.y_full, f2.y_full, pcfg);
                if (!ps.valid) continue;
                const int ply_p = std::clamp<int>(static_cast<int>(pr.first.ply), 0, 59);
                const double s = inv_p * ((ply_p >= 24 && ply_p <= 44) ? 1.5 : 1.0);
                backward_from_cache(f1, s * ps.dv1, cfg, tw);
                backward_from_cache(f2, s * ps.dv2, cfg, tw);
            }
        }

        FullGrad fg;
        fg.w.assign(w_.size(), 0.0);
        fg.e.assign(e_.size(), 0.0);
        fg.o.assign(o_.size(), 0.0);
        fg.s2.assign(s2_.size(), 0.0);
        fg.vmob_mob.assign(vmob_mob_.size(), 0.0);
        fg.vmob_pot.assign(vmob_pot_.size(), 0.0);
        fg.bias.assign(kNumStages, 0.0);
        for (const auto& kv : tw.g_w)      fg.w[kv.key]        += static_cast<double>(kv.val);
        for (const auto& kv : tw.g_e)      fg.e[kv.key]        += static_cast<double>(kv.val);
        for (const auto& kv : tw.g_o)      fg.o[kv.key]        += static_cast<double>(kv.val);
        for (const auto& kv : tw.g_s2)     fg.s2[kv.key]       += static_cast<double>(kv.val);
        for (const auto& kv : tw.g_vm_mob) fg.vmob_mob[kv.key] += static_cast<double>(kv.val);
        for (const auto& kv : tw.g_vm_pot) fg.vmob_pot[kv.key] += static_cast<double>(kv.val);
        for (int st = 0; st < kNumStages; ++st) fg.bias[static_cast<size_t>(st)] = tw.g_bias[static_cast<size_t>(st)];
        return fg;
    }

    EoFmValReport evaluate_val_indices(const MmapRingBufferV2& ring,
                                       const std::vector<uint64_t>& val_indices,
                                       const std::vector<uint64_t>& val_pair_indices,
                                       const EoFmTrainConfig& cfg,
                                       size_t max_eval = 150000) const {
        EoFmValReport rep{};
        if (val_indices.empty()) return rep;
        EoFmTrainConfig eval_cfg = cfg;
        eval_cfg.apply_dropout = false;

        const size_t stride = std::max<size_t>(1, val_indices.size() / std::max<size_t>(1, max_eval));
        double sum_abs = 0.0, sum_sq = 0.0;
        uint64_t n_all = 0;
        double mid_abs = 0.0; uint64_t n_mid = 0;
        double fl_sq = 0.0;   uint64_t n_fl = 0;

        struct Bk { double sv = 0, sy = 0; std::vector<std::pair<double, double>> vy; };
        std::array<Bk, 6> bks{};

        for (size_t k = 0; k < val_indices.size(); k += stride) {
            const Sample32& s = ring.at(val_indices[k]);
            if (s.weight_q8 == 0u) continue;
            const ForwardCache fc = forward_fp32(s.P, s.O, static_cast<int>(s.ply), eval_cfg, 0ULL);
            double y = 0.0;
            (void)compute_sample_weight_and_target(s, y);
            const double err = fc.y_full - y;
            sum_abs += std::abs(err);
            sum_sq  += err * err;
            ++n_all;

            const int ply = static_cast<int>(s.ply);
            if (ply >= 30 && ply <= 39) {
                mid_abs += std::abs(err);
                ++n_mid;
                if ((s.flags & (S32_IS_LEAF_RESEARCH | S32_IS_FORK | S32_PAIR_SECOND)) != 0u) {
                    fl_sq += err * err;
                    ++n_fl;
                }
            }
            if ((s.flags & S32_IS_LEAF_RESEARCH) == 0u) {
                auto& b = bks[static_cast<size_t>(fc.bucket)];
                b.sv += fc.y_full;
                b.sy += y;
                b.vy.emplace_back(fc.y_full, y);
            }
        }

        rep.overall_mae_discs  = n_all ? (sum_abs / static_cast<double>(n_all)) : 0.0;
        rep.overall_rmse_discs = n_all ? std::sqrt(sum_sq / static_cast<double>(n_all)) : 0.0;
        rep.mid20_30_mae       = n_mid ? (mid_abs / static_cast<double>(n_mid)) : rep.overall_mae_discs;
        rep.fork_leaf_rmse     = n_fl  ? std::sqrt(fl_sq / static_cast<double>(n_fl)) : rep.overall_rmse_discs;

        double max_se = 0.0, sum_se = 0.0; int bcnt = 0;
        for (int b = 0; b < 6; ++b) {
            if (bks[b].vy.size() < 32u) {
                rep.bucket_slopes[b] = 1.0;
                continue;
            }
            const double n = static_cast<double>(bks[b].vy.size());
            const double vb = bks[b].sv / n, yb = bks[b].sy / n;
            double sc = 0.0, sv2 = 0.0;
            for (const auto& [v, y] : bks[b].vy) {
                sc  += (v - vb) * (y - yb);
                sv2 += (v - vb) * (v - vb);
            }
            const double sl = (sv2 > 1e-6) ? (sc / sv2) : 1.0;
            rep.bucket_slopes[b] = sl;
            const double se = std::abs(sl - 1.0);
            max_se = std::max(max_se, se);
            sum_se += se;
            ++bcnt;
        }
        rep.max_slope_err  = max_se;
        rep.mean_slope_err = (bcnt > 0) ? (sum_se / static_cast<double>(bcnt)) : 0.0;

        // Val pair ranking accuracy
        uint64_t p_ok = 0, p_tot = 0;
        const size_t pstride = std::max<size_t>(1, val_pair_indices.size() / 20000u);
        for (size_t k = 0; k < val_pair_indices.size(); k += pstride) {
            const uint64_t idx = val_pair_indices[k];
            const Sample32& s1 = ring.at(idx);
            const Sample32& s2 = ring.at(idx + 1ULL);
            const double y1 = q8_to_discs(s1.root_q_q8);
            const double y2 = q8_to_discs(s2.root_q_q8);
            if (std::abs(y1 - y2) < 0.5 || std::abs(y1 - y2) > 8.0) continue;
            const ForwardCache f1 = forward_fp32(s1.P, s1.O, static_cast<int>(s1.ply), eval_cfg, 0ULL);
            const ForwardCache f2 = forward_fp32(s2.P, s2.O, static_cast<int>(s2.ply), eval_cfg, 0ULL);
            const double sg1 = ((s1.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0 : 1.0;
            const double sg2 = ((s2.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0 : 1.0;
            const double dv  = sg1 * f1.y_full - sg2 * f2.y_full;
            if ((y1 > y2 && dv > 0.0) || (y2 > y1 && dv < 0.0)) ++p_ok;
            ++p_tot;
        }
        rep.pair_acc = p_tot ? (static_cast<double>(p_ok) / static_cast<double>(p_tot)) : 0.5;
        rep.composite_score = 0.50 * rep.mid20_30_mae
                            + 0.25 * rep.overall_mae_discs
                            + 0.15 * rep.fork_leaf_rmse
                            + 0.40 * rep.mean_slope_err
                            - 0.60 * rep.pair_acc;
        return rep;
    }

    // Phase 3 Step A: Per-stage unit-slope Huber IRLS recalibration on Val high-confidence samples
    void recalibrate_unit_slopes(const MmapRingBufferV2& ring,
                                 const std::vector<uint64_t>& val_indices,
                                 const EoFmTrainConfig& cfg) {
        EoFmTrainConfig eval_cfg = cfg;
        eval_cfg.apply_dropout = false;
        std::array<std::vector<std::pair<double, double>>, kNumStages> stage_vy;
        const size_t stride = std::max<size_t>(1, val_indices.size() / 200000u);
        for (size_t k = 0; k < val_indices.size(); k += stride) {
            const Sample32& s = ring.at(val_indices[k]);
            if (s.weight_q8 == 0u) continue;
            const bool hi_conf = ((s.flags & S32_ENDGAME_EXACT) != 0u) || (s.depth_eff >= 10u);
            if (!hi_conf) continue;
            const ForwardCache fc = forward_fp32(s.P, s.O, static_cast<int>(s.ply), eval_cfg, 0ULL);
            double y = 0.0;
            (void)compute_sample_weight_and_target(s, y);
            stage_vy[static_cast<size_t>(fc.st)].emplace_back(fc.y_full, y);
        }

        for (int st = 0; st < kNumStages; ++st) {
            std::vector<std::pair<double, double>> pts = stage_vy[static_cast<size_t>(st)];
            // Pool strictly with same-parity neighbors only when sample count < 500
            for (int dist = 2; pts.size() < 500u && dist <= 8; dist += 2) {
                if (st - dist >= 0) {
                    const auto& v = stage_vy[static_cast<size_t>(st - dist)];
                    pts.insert(pts.end(), v.begin(), v.end());
                }
                if (st + dist < kNumStages) {
                    const auto& v = stage_vy[static_cast<size_t>(st + dist)];
                    pts.insert(pts.end(), v.begin(), v.end());
                }
            }
            if (pts.size() < 64u) continue;

            // Huber IRLS fit y ≈ alpha * v + beta
            double alpha = 1.0, beta = 0.0;
            const double delta = band_schedule(st >> 1).huber_delta;
            for (int it = 0; it < 6; ++it) {
                double sw = 0.0, sv = 0.0, sy = 0.0;
                for (const auto& [v, y] : pts) {
                    const double r = std::abs(y - (alpha * v + beta));
                    const double w = (r <= delta) ? 1.0 : (delta / r);
                    sw += w; sv += w * v; sy += w * y;
                }
                if (sw <= 1e-6) break;
                const double vm = sv / sw, ym = sy / sw;
                double sc = 0.0, sv2 = 0.0;
                for (const auto& [v, y] : pts) {
                    const double r = std::abs(y - (alpha * v + beta));
                    const double w = (r <= delta) ? 1.0 : (delta / r);
                    sc  += w * (v - vm) * (y - ym);
                    sv2 += w * (v - vm) * (v - vm);
                }
                if (sv2 <= 1e-6) break;
                alpha = sc / sv2;
                beta  = ym - alpha * vm;
            }
            if (alpha < 0.80 || alpha > 1.25) continue;

            // Apply exact affine correction v_new = alpha * v + beta:
            //   linear_term *= alpha, fm_term *= alpha (factors *= sqrt(alpha)),
            //   bias = alpha * bias + beta.
            // Notice: if y ≈ alpha * v + beta, calibrated output should be alpha * v + beta!
            const float a_f  = static_cast<float>(alpha);
            const float sa_f = static_cast<float>(std::sqrt(alpha));

            const size_t w_beg  = static_cast<size_t>(st) * n_s1_d4_;
            const size_t s2_beg = static_cast<size_t>(st) * n_s2_d4_;
            const size_t vm_beg = static_cast<size_t>(st) * kVmobStride;
            const size_t fm_beg = static_cast<size_t>(st) * n_s1_gz2_ * 6u;

            for (uint32_t i = 0; i < n_s1_d4_; ++i) {
                w_[w_beg + i] = std::clamp(w_[w_beg + i] * a_f, -12.5f, 12.5f);
            }
            for (uint32_t i = 0; i < n_s2_d4_; ++i) {
                s2_[s2_beg + i] = std::clamp(s2_[s2_beg + i] * a_f, -15.5f, 15.5f);
            }
            for (int i = 0; i < kVmobStride; ++i) {
                const size_t idx = vm_beg + static_cast<size_t>(i);
                vmob_mob_[idx] = std::clamp(vmob_mob_[idx] * a_f, -15.85f, 15.85f);
                vmob_pot_[idx] = std::clamp(vmob_pot_[idx] * a_f, -15.85f, 15.85f);
            }
            for (size_t i = 0; i < static_cast<size_t>(n_s1_gz2_) * 6u; ++i) {
                e_[fm_beg + i] *= sa_f;
                o_[fm_beg + i] *= sa_f;
            }
            bias_[static_cast<size_t>(st)] = bias_[static_cast<size_t>(st)] * a_f + static_cast<float>(beta);
        }
    }

    // Exact lossless per-stage, per-channel bilinear gauge balancing:
    // Rescales (e[:, d], o[:, d]) by (gamma, 1/gamma) so max|e[:, d]| == max|o[:, d]|,
    // leaving all inner products <e_i, o_j> unchanged while maximizing int8 S_eo precision.
    void balance_fm_gauges(int min_fm_count = 15, bool use_eb_shrink = true) noexcept {
        for (int st = 0; st < kNumStages; ++st) {
            const size_t gz_base = static_cast<size_t>(st) * n_s1_gz2_;
            for (int d = 0; d < 6; ++d) {
                double max_e = 0.0;
                double max_o = 0.0;
                for (uint32_t g = 0; g < n_s1_gz2_; ++g) {
                    const uint32_t n = cnt_s1_gz2_[gz_base + g];
                    if (n < static_cast<uint32_t>(min_fm_count)) continue;
                    const double eb = use_eb_shrink
                        ? std::sqrt(static_cast<double>(n) / (static_cast<double>(n) + 25.0))
                        : 1.0;
                    const size_t off = (gz_base + g) * 6u + static_cast<size_t>(d);
                    max_e = std::max(max_e, std::abs(static_cast<double>(e_[off])) * eb);
                    max_o = std::max(max_o, std::abs(static_cast<double>(o_[off])) * eb);
                }
                if (max_e > 1e-4 && max_o > 1e-4) {
                    const float gamma = static_cast<float>(std::clamp(std::sqrt(max_o / max_e), 0.1, 10.0));
                    const float inv_g = 1.0f / gamma;
                    for (uint32_t g = 0; g < n_s1_gz2_; ++g) {
                        const size_t off = (gz_base + g) * 6u + static_cast<size_t>(d);
                        e_[off] *= gamma;
                        o_[off] *= inv_g;
                    }
                }
            }
        }
    }

    // Phase 3 Step B: Frozen-trunk Out-of-Fold Faithful Heteroscedastic sigma training on Val
    // Targets squared Stage-1 residual r_1^2 = (y_full - y_s1)^2 with non-negative var_fp >= 0.
    // Returns initial and final mean Val NLL.
    std::pair<double, double> train_faithful_sigma_oof(const MmapRingBufferV2& ring,
                                                       const std::vector<uint64_t>& val_indices,
                                                       const EoFmTrainConfig& cfg) {
        if (val_indices.empty()) return {0.0, 0.0};
        EoFmTrainConfig eval_cfg = cfg;
        eval_cfg.apply_dropout = false;

        struct SigSample {
            uint8_t  st;
            uint32_t gz2[kNumS1Inst];
            float    r1_sq;
        };
        std::vector<SigSample> samples;
        samples.reserve(val_indices.size());
        for (uint64_t idx : val_indices) {
            const Sample32& s = ring.at(idx);
            if (s.weight_q8 == 0u) continue;
            const ForwardCache fc = forward_fp32(s.P, s.O, static_cast<int>(s.ply), eval_cfg, 0ULL);
            const double r1 = fc.y_full - fc.y_s1;
            const double r1_sq = std::clamp(r1 * r1, 0.01, 36.0);
            SigSample ss{};
            ss.st = static_cast<uint8_t>(fc.st);
            for (int p = 0; p < kNumS1Inst; ++p) ss.gz2[p] = fc.s1_gz2[p];
            ss.r1_sq = static_cast<float>(r1_sq);
            samples.push_back(ss);
        }
        if (samples.empty()) return {0.0, 0.0};

        // Initialize non-negative var_fp smoothly at ~0.04 disc^2/pat (~1.04 disc^2 total)
        std::fill(var_fp_.begin(), var_fp_.end(), 0.04f);
        std::fill(m_var_.begin(), m_var_.end(), 0.0f);
        std::fill(v_var_.begin(), v_var_.end(), 0.0f);

        auto compute_val_nll = [&]() -> double {
            double nll = 0.0;
            for (const auto& ss : samples) {
                const size_t base = static_cast<size_t>(ss.st) * n_s1_gz2_;
                double s2_var = 0.0;
                for (int p = 0; p < kNumS1Inst; ++p) {
                    s2_var += static_cast<double>(var_fp_[base + ss.gz2[p]]);
                }
                const double sig2 = std::max(0.04, s2_var);
                nll += 0.5 * (std::log(sig2) + static_cast<double>(ss.r1_sq) / sig2);
            }
            return nll / static_cast<double>(samples.size());
        };

        const double nll_init = compute_val_nll();
        const int epochs = std::max(1, cfg.sigma_epochs);
        const size_t bs = std::min<size_t>(static_cast<size_t>(cfg.batch_size), samples.size());
        const size_t steps_per_epoch = std::max<size_t>(1, samples.size() / bs);
        uint32_t adam_t = 0u;
        std::vector<uint32_t> perm(samples.size());
        for (size_t i = 0; i < samples.size(); ++i) perm[i] = static_cast<uint32_t>(i);
        uint64_t rng = seed_ ^ 0x516A00001ULL;

        std::vector<SparseKV> grad_kv;
        grad_kv.reserve(bs * kNumS1Inst);
        std::vector<uint32_t> uniq_keys;

        for (int ep = 0; ep < epochs; ++ep) {
            for (size_t i = samples.size() - 1; i > 0; --i) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                const size_t j = static_cast<size_t>((rng >> 32) % (i + 1));
                std::swap(perm[i], perm[j]);
            }
            const float lr = 0.015f * (0.5f * (1.0f + std::cos(3.14159265f * static_cast<float>(ep) / static_cast<float>(epochs))));
            for (size_t stp = 0; stp < steps_per_epoch; ++stp) {
                grad_kv.clear();
                const size_t beg = stp * bs;
                const size_t end = std::min(beg + bs, samples.size());
                const double inv_n = 1.0 / static_cast<double>(end - beg);
                for (size_t k = beg; k < end; ++k) {
                    const auto& ss = samples[perm[k]];
                    const size_t base = static_cast<size_t>(ss.st) * n_s1_gz2_;
                    double s2_var = 0.0;
                    for (int p = 0; p < kNumS1Inst; ++p) {
                        s2_var += static_cast<double>(var_fp_[base + ss.gz2[p]]);
                    }
                    const double sig2 = std::max(0.04, s2_var);
                    const double g_sig2 = (s2_var > 0.04)
                        ? (inv_n * 0.5 * (1.0 / sig2 - static_cast<double>(ss.r1_sq) / (sig2 * sig2)))
                        : 0.0;
                    if (g_sig2 != 0.0) {
                        const float gf = static_cast<float>(g_sig2);
                        for (int p = 0; p < kNumS1Inst; ++p) {
                            grad_kv.push_back(SparseKV{static_cast<uint32_t>(base + ss.gz2[p]), gf});
                        }
                    }
                }
                if (grad_kv.empty()) continue;
                std::sort(grad_kv.begin(), grad_kv.end(), [](const SparseKV& a, const SparseKV& b) {
                    return a.key < b.key;
                });

                ++adam_t;
                const float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(adam_t));
                const float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(adam_t));

                struct VarCoal {
                    uint32_t k;
                    float    g;
                    float    avg_nbr;
                    bool     has_nbr;
                };
                std::vector<VarCoal> coal;
                coal.reserve(grad_kv.size());
                size_t pos = 0;
                while (pos < grad_kv.size()) {
                    const uint32_t k = grad_kv[pos].key;
                    double g = grad_kv[pos].val;
                    ++pos;
                    while (pos < grad_kv.size() && grad_kv[pos].key == k) {
                        g += grad_kv[pos].val;
                        ++pos;
                    }
                    const int stage = static_cast<int>(k / n_s1_gz2_);
                    const uint32_t cid = k - static_cast<uint32_t>(stage) * n_s1_gz2_;
                    double nbr_sum = 0.0;
                    int nbr_cnt = 0;
                    if (stage - 2 >= 0) {
                        nbr_sum += static_cast<double>(var_fp_[static_cast<size_t>(stage - 2) * n_s1_gz2_ + cid]);
                        ++nbr_cnt;
                    }
                    if (stage + 2 < kNumStages) {
                        nbr_sum += static_cast<double>(var_fp_[static_cast<size_t>(stage + 2) * n_s1_gz2_ + cid]);
                        ++nbr_cnt;
                    }
                    const float avg_nbr = (nbr_cnt > 0) ? static_cast<float>(nbr_sum / static_cast<double>(nbr_cnt)) : 0.0f;
                    coal.push_back(VarCoal{k, static_cast<float>(g), avg_nbr, nbr_cnt > 0});
                }
                for (const auto& vc : coal) {
                    const uint32_t k = vc.k;
                    const float gf = vc.g;
                    float& mv = m_var_[k];
                    float& vv = v_var_[k];
                    mv = 0.9f * mv + 0.1f * gf;
                    vv = 0.999f * vv + 0.001f * gf * gf;
                    const float mhat = mv / bc1;
                    const float vhat = vv / bc2;
                    float nxt = var_fp_[k] * (1.0f - lr * 1e-4f) - lr * mhat / (std::sqrt(vhat) + 1e-8f);
                    if (vc.has_nbr) {
                        nxt -= lr * 0.02f * (nxt - vc.avg_nbr);
                    }
                    var_fp_[k] = std::clamp(nxt, 0.0f, 1.25f);
                }
            }
        }
        const double nll_final = compute_val_nll();
        return {nll_init, nll_final};
    }

    // Export quantized .p2z Weights (with Empirical Bayes shrinkage + self-interaction absorption)
    std::shared_ptr<EvalT::Weights> export_quantized_weights(int min_fm_count = 15,
                                                             bool use_eb_shrink = true) const {
        auto w = std::make_shared<EvalT::Weights>();
        const auto& tbl = EvalT::tables();
        const auto& ct  = canon_tables();

        for (int st = 0; st < kNumStages; ++st) {
            auto& tab = w->stages[static_cast<size_t>(st)];
            const size_t w_base  = static_cast<size_t>(st) * n_s1_d4_;
            const size_t gz_base = static_cast<size_t>(st) * n_s1_gz2_;
            const size_t s2_base = static_cast<size_t>(st) * n_s2_d4_;
            const size_t vm_base = static_cast<size_t>(st) * kVmobStride;

            // Find max(|e|, |o|) after EB shrinkage for this stage
            double max_eo = 0.05;
            for (uint32_t g = 0; g < n_s1_gz2_; ++g) {
                const uint32_t n = cnt_s1_gz2_[gz_base + g];
                if (n < static_cast<uint32_t>(min_fm_count)) continue;
                const double eb = use_eb_shrink ? std::sqrt(static_cast<double>(n) / (static_cast<double>(n) + 25.0)) : 1.0;
                const size_t off = (gz_base + g) * 6u;
                for (int d = 0; d < 6; ++d) {
                    max_eo = std::max(max_eo, std::abs(static_cast<double>(e_[off + d])) * eb);
                    max_eo = std::max(max_eo, std::abs(static_cast<double>(o_[off + d])) * eb);
                }
            }

            const double ratio = max_eo / 127.0;
            const double raw_scale = std::ceil(8388608.0 * ratio * ratio);
            const int32_t fm_sc = static_cast<int32_t>(std::clamp(raw_scale, 32.0, 32767.0));
            tab.fm_scale = static_cast<int16_t>(fm_sc);
            const double S_eo = std::sqrt(8388608.0 / static_cast<double>(fm_sc));

            // Quantize Stage-1 (164,025 states): e_q, o_q, var_q, and w_tilde = round(w_eb * 2048 - self_q4)
            for (int raw_s = 0; raw_s < kS1States; ++raw_s) {
                const uint32_t d4c  = ct.s1_d4_canon[static_cast<size_t>(raw_s)];
                const uint32_t gzc  = ct.s1_gz2_canon[static_cast<size_t>(raw_s)];
                const int8_t   sgn  = ct.s1_gz2_sign[static_cast<size_t>(raw_s)];
                const uint32_t nw   = cnt_s1_d4_[w_base + d4c];
                const uint32_t ngz  = cnt_s1_gz2_[gz_base + gzc];
                const double eb_w   = (use_eb_shrink && nw > 0u) ? (static_cast<double>(nw) / (static_cast<double>(nw) + 8.0)) : 1.0;
                const double w_fp   = static_cast<double>(w_[w_base + d4c]) * eb_w;

                auto& dst = tab.s1[raw_s];
                double self_q4 = 0.0;
                if (ngz >= static_cast<uint32_t>(min_fm_count)) {
                    const double eb_v = use_eb_shrink ? std::sqrt(static_cast<double>(ngz) / (static_cast<double>(ngz) + 25.0)) : 1.0;
                    const size_t off  = (gz_base + gzc) * 6u;
                    int32_t dot_eo = 0;
                    for (int d = 0; d < 6; ++d) {
                        const double ev = static_cast<double>(e_[off + d]) * eb_v;
                        const double ov = static_cast<double>(o_[off + d]) * eb_v * static_cast<double>(sgn);
                        dst.e[d] = eval::clamp_s8_sym(static_cast<int32_t>(std::lround(ev * S_eo)));
                        dst.o[d] = (sgn == 0) ? int8_t{0} : eval::clamp_s8_sym(static_cast<int32_t>(std::lround(ov * S_eo)));
                        dot_eo  += static_cast<int32_t>(dst.e[d]) * static_cast<int32_t>(dst.o[d]);
                    }
                    self_q4 = (static_cast<double>(fm_sc) / 4096.0) * static_cast<double>(dot_eo);
                } else {
                    for (int d = 0; d < 6; ++d) { dst.e[d] = 0; dst.o[d] = 0; }
                }
                dst.w_tilde = eval::clamp_s16_sym(static_cast<int32_t>(std::lround(w_fp * 2048.0 - self_q4)));

                const double v_q = std::lround(static_cast<double>(var_fp_[gz_base + gzc]) * 2048.0);
                dst.var = static_cast<uint16_t>(std::clamp(v_q, 0.0, 65535.0));
            }

            // Quantize Stage-2 Rest (180,063 states)
            for (int raw_s = 0; raw_s < kS2States; ++raw_s) {
                const uint32_t d4c = ct.s2_d4_canon[static_cast<size_t>(raw_s)];
                const uint32_t nw  = cnt_s2_d4_[s2_base + d4c];
                const double eb_w  = (use_eb_shrink && nw > 0u) ? (static_cast<double>(nw) / (static_cast<double>(nw) + 8.0)) : 1.0;
                const double s2_fp = static_cast<double>(s2_[s2_base + d4c]) * eb_w;
                tab.s2[raw_s] = eval::clamp_s16_sym(static_cast<int32_t>(std::lround(s2_fp * 2048.0)));
            }

            // Quantize VMob + bias
            for (int a = 0; a < kVmobBins; ++a) {
                for (int b = 0; b < kVmobBins; ++b) {
                    const size_t idx = vm_base + static_cast<size_t>(a * kVmobBins + b);
                    tab.vmob_mob[a][b] = eval::clamp_s16_sym(static_cast<int32_t>(std::lround(static_cast<double>(vmob_mob_[idx]) * 2048.0)));
                    tab.vmob_pot[a][b] = eval::clamp_s16_sym(static_cast<int32_t>(std::lround(static_cast<double>(vmob_pot_[idx]) * 2048.0)));
                }
            }
            tab.linear_bias = static_cast<int32_t>(std::lround(static_cast<double>(bias_[static_cast<size_t>(st)]) * 2048.0));
        }

        (void)tbl;
        w->symmetrize();
        return w;
    }

    // Verify Quantization Gate (FP32 exact non-EB vs quantized weights)
    std::pair<double, double> verify_quantization_gate(const std::vector<Sample32>& samples,
                                                       const EvalT::Weights& qw,
                                                       int min_fm_count = 15,
                                                       bool use_eb_shrink = true) const {
        auto wp = std::make_shared<EvalT::Weights>();
        wp->stages = qw.stages;
        EvalT ev(wp);
        EoFmTrainConfig ref_cfg{};
        ref_cfg.fm_enabled   = true;
        ref_cfg.apply_dropout = false;
        ref_cfg.min_fm_count = min_fm_count;

        double sum_sq = 0.0, max_err = 0.0;
        size_t n = 0;
        for (const auto& s : samples) {
            if (s.weight_q8 == 0u) continue;
            // Compare quantized evaluator against FP32 reference with matching EB flag
            const double fp = use_eb_shrink
                ? eval_fp32_with_eb_ref(s.P, s.O, static_cast<int>(s.ply), min_fm_count)
                : forward_fp32(s.P, s.O, static_cast<int>(s.ply), ref_cfg, 0ULL).y_full;
            const double fp_clamped = std::clamp(fp, -64.0, 64.0);
            const auto eo = ev.evaluate_stateless(s.P, s.O, static_cast<int>(s.ply));
            const double q_discs = static_cast<double>(eo.score) / static_cast<double>(SCORE_UNIT);
            const double err = std::abs(fp_clamped - q_discs);
            sum_sq += err * err;
            max_err = std::max(max_err, err);
            ++n;
        }
        return {n ? std::sqrt(sum_sq / static_cast<double>(n)) : 0.0, max_err};
    }

    // Full 3-Stage Tabula-Rasa Training Pipeline on MmapRingBufferV2
    EoFmPipelineReport train_from_ring_v2(const MmapRingBufferV2& ring,
                                          const std::string& out_p2z_path,
                                          const EoFmTrainConfig& cfg) {
        const auto t_start = std::chrono::steady_clock::now();
        EoFmPipelineReport rep{};
        const uint64_t total_sz = ring.size();
        if (total_sz < 1000ULL) return rep;

        // 1. Deterministic 97% Train / 3% Val pair-aligned split (keeps sibling Sample32Pair together)
        std::vector<uint64_t> train_indices;
        std::vector<uint64_t> val_indices;
        std::vector<uint64_t> train_pair_indices;
        std::vector<uint64_t> val_pair_indices;
        std::vector<uint64_t> recent_train_indices;
        std::vector<uint64_t> recent_train_pair_indices;
        train_indices.reserve(static_cast<size_t>(total_sz));
        val_indices.reserve(static_cast<size_t>(total_sz / 25ULL));

        const uint64_t wp  = ring.write_pos();
        const uint64_t cap = ring.capacity();
        const uint64_t eff_recent_win = (cfg.recent_ratio > 0.0f && total_sz >= 4ULL)
            ? ((cfg.recent_window > 0ULL) ? std::min(total_sz, cfg.recent_window) : std::max<uint64_t>(2ULL, total_sz / 5ULL))
            : 0ULL;

        auto split_is_val = [](uint64_t pair_id) noexcept -> bool {
            uint64_t z = pair_id * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return ((z ^ (z >> 31)) % 100ULL) < 3ULL;
        };

        for (uint64_t i = 0; i < total_sz; ++i) {
            const Sample32& s = ring.at(i);
            if (s.weight_q8 == 0u) continue;
            const bool is_val = split_is_val(i >> 1);
            const uint64_t age = (i < wp) ? (wp - i) : (wp + cap - i);
            const bool is_recent = (eff_recent_win > 0ULL) && !is_val && (age >= 1ULL) && (age <= eff_recent_win);
            if (is_val) {
                val_indices.push_back(i);
            } else {
                train_indices.push_back(i);
                if (is_recent) recent_train_indices.push_back(i);
            }

            if ((i & 1ULL) == 0ULL && i + 1ULL < total_sz && (s.flags & S32_PAIR_FIRST) != 0u) {
                const Sample32& s2 = ring.at(i + 1ULL);
                if ((s2.flags & S32_PAIR_SECOND) != 0u && s.pair_salt != 0u &&
                    s.pair_salt == s2.pair_salt && s2.weight_q8 > 0u) {
                    const double dy = std::abs(q8_to_discs(s.root_q_q8) - q8_to_discs(s2.root_q_q8));
                    if (dy >= 0.5 && dy <= 8.0) {
                        if (is_val) {
                            val_pair_indices.push_back(i);
                        } else {
                            train_pair_indices.push_back(i);
                            if (is_recent) recent_train_pair_indices.push_back(i);
                        }
                    }
                }
            }
        }
        rep.train_count = train_indices.size();
        rep.val_count   = val_indices.size();
        std::printf("[EoFmTrainer] Split: Train=%llu (pairs=%llu), Val=%llu (pairs=%llu)",
                    static_cast<unsigned long long>(rep.train_count),
                    static_cast<unsigned long long>(train_pair_indices.size()),
                    static_cast<unsigned long long>(rep.val_count),
                    static_cast<unsigned long long>(val_pair_indices.size()));
        if (cfg.recent_ratio > 0.0f && eff_recent_win > 0ULL) {
            std::printf(" | Recent(ratio=%.2f, win=%llu): Train=%llu (pairs=%llu)",
                        cfg.recent_ratio,
                        static_cast<unsigned long long>(eff_recent_win),
                        static_cast<unsigned long long>(recent_train_indices.size()),
                        static_cast<unsigned long long>(recent_train_pair_indices.size()));
        }
        std::printf("\n");
        std::fflush(stdout);

        // 2. 1-pass 4T parallel scan to count exact train occurrences per (stage, canon_state)
        {
            const auto& tbl = EvalT::tables();
            const auto& ct  = canon_tables();
            const int nth = std::max(1, cfg.num_threads);
            std::vector<std::vector<uint32_t>> t_d4(static_cast<size_t>(nth), std::vector<uint32_t>(cnt_s1_d4_.size(), 0u));
            std::vector<std::vector<uint32_t>> t_gz(static_cast<size_t>(nth), std::vector<uint32_t>(cnt_s1_gz2_.size(), 0u));
            std::vector<std::vector<uint32_t>> t_s2(static_cast<size_t>(nth), std::vector<uint32_t>(cnt_s2_d4_.size(), 0u));

            auto scan_worker = [&](int tid) {
                const size_t beg = (train_indices.size() * static_cast<size_t>(tid)) / static_cast<size_t>(nth);
                const size_t end = (train_indices.size() * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nth);
                auto& ld4 = t_d4[static_cast<size_t>(tid)];
                auto& lgz = t_gz[static_cast<size_t>(tid)];
                auto& ls2 = t_s2[static_cast<size_t>(tid)];
                uint8_t trit[64];
                for (size_t k = beg; k < end; ++k) {
                    const Sample32& s = ring.at(train_indices[k]);
                    const int st = EvalT::stage_for_ply(static_cast<int>(s.ply));
                    const size_t wb  = static_cast<size_t>(st) * n_s1_d4_;
                    const size_t gb  = static_cast<size_t>(st) * n_s1_gz2_;
                    const size_t s2b = static_cast<size_t>(st) * n_s2_d4_;
                    for (int sq = 0; sq < 64; ++sq) {
                        const uint64_t bit = 1ULL << sq;
                        trit[sq] = (s.O & bit) ? 2u : ((s.P & bit) ? 0u : 1u);
                    }
                    for (int p = 0; p < kNumS1Inst; ++p) {
                        const auto& ps = tbl.pats[static_cast<size_t>(p)];
                        uint32_t raw_idx = 0, mul = 1;
                        for (int i = 0; i < ps.num_cells; ++i) {
                            raw_idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                            mul *= 3u;
                        }
                        const uint32_t goff = ps.table_offset + raw_idx;
                        ++ld4[wb + ct.s1_d4_canon[goff]];
                        ++lgz[gb + ct.s1_gz2_canon[goff]];
                    }
                    for (int p = 0; p < kNumS2Inst; ++p) {
                        const auto& ps = tbl.pats[static_cast<size_t>(kNumS1Inst + p)];
                        uint32_t raw_idx = 0, mul = 1;
                        for (int i = 0; i < ps.num_cells; ++i) {
                            raw_idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                            mul *= 3u;
                        }
                        ++ls2[s2b + ct.s2_d4_canon[ps.table_offset + raw_idx]];
                    }
                }
            };
            std::vector<std::thread> ths;
            for (int t = 0; t < nth; ++t) ths.emplace_back(scan_worker, t);
            for (auto& th : ths) th.join();

            for (int t = 0; t < nth; ++t) {
                for (size_t i = 0; i < cnt_s1_d4_.size(); ++i)  cnt_s1_d4_[i]  += t_d4[static_cast<size_t>(t)][i];
                for (size_t i = 0; i < cnt_s1_gz2_.size(); ++i) cnt_s1_gz2_[i] += t_gz[static_cast<size_t>(t)][i];
                for (size_t i = 0; i < cnt_s2_d4_.size(); ++i)  cnt_s2_d4_[i]  += t_s2[static_cast<size_t>(t)][i];
            }
            size_t cold_cnt = 0;
            for (uint32_t c : cnt_s1_gz2_) {
                if (c < static_cast<uint32_t>(cfg.min_fm_count)) ++cold_cnt;
            }
            std::printf("[EoFmTrainer] Exact Train Count Scan complete: S1_GZ2=%zu, active(n>=%d)=%zu (cold_zero=%.1f%%)\n",
                        cnt_s1_gz2_.size(), cfg.min_fm_count, cnt_s1_gz2_.size() - cold_cnt,
                        100.0 * static_cast<double>(cold_cnt) / static_cast<double>(std::max<size_t>(1, cnt_s1_gz2_.size())));
            std::fflush(stdout);
        }

        // Helper to draw shuffled mini-batches via permutation walk
        const size_t bs = static_cast<size_t>(std::max(64, cfg.batch_size));
        const size_t ps_bs = static_cast<size_t>(std::max(0, cfg.pairs_per_step));
        std::vector<Sample32> batch_buf;
        std::vector<Sample32Pair> pair_buf;
        uint64_t rng = seed_ ^ 0xA1B2C3D4E5F60708ULL;
        auto next_u64 = [&]() noexcept -> uint64_t {
            uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };

        const uint64_t recent_thresh = (cfg.recent_ratio > 0.0f)
            ? static_cast<uint64_t>(std::clamp(cfg.recent_ratio, 0.0f, 1.0f) * 10000.0f)
            : 0ULL;

        auto run_epoch_steps = [&](size_t num_steps, size_t step_offset, size_t total_phase_steps,
                                   const EoFmTrainConfig& base_cfg, float lr0, float lr1,
                                   const char* tag) {
            for (size_t stp = 0; stp < num_steps; ++stp) {
                const double progress = static_cast<double>(step_offset + stp) / static_cast<double>(std::max<size_t>(1, total_phase_steps - 1));
                const float lr_cur = lr1 + 0.5f * (lr0 - lr1) * (1.0f + static_cast<float>(std::cos(3.14159265358979 * progress)));
                EoFmTrainConfig scfg = base_cfg;
                scfg.lr = lr_cur;

                batch_buf.clear();
                batch_buf.reserve(bs);
                for (size_t k = 0; k < bs; ++k) {
                    const bool pick_recent = (recent_thresh > 0ULL && !recent_train_indices.empty() &&
                                              (next_u64() % 10000ULL) < recent_thresh);
                    const auto& pool = pick_recent ? recent_train_indices : train_indices;
                    const uint64_t ridx = pool[static_cast<size_t>(next_u64() % pool.size())];
                    batch_buf.push_back(ring.at(ridx));
                }
                pair_buf.clear();
                if (ps_bs > 0u && !train_pair_indices.empty()) {
                    pair_buf.reserve(ps_bs);
                    for (size_t k = 0; k < ps_bs; ++k) {
                        const bool pick_recent = (recent_thresh > 0ULL && !recent_train_pair_indices.empty() &&
                                                  (next_u64() % 10000ULL) < recent_thresh);
                        const auto& ppool = pick_recent ? recent_train_pair_indices : train_pair_indices;
                        const uint64_t pidx = ppool[static_cast<size_t>(next_u64() % ppool.size())];
                        Sample32 s1 = ring.at(pidx);
                        Sample32 s2 = ring.at(pidx + 1ULL);
                        if (q8_to_discs(s1.root_q_q8) < q8_to_discs(s2.root_q_q8)) std::swap(s1, s2);
                        pair_buf.push_back(Sample32Pair{s1, s2});
                    }
                }
                const auto m = train_step(batch_buf, scfg, pair_buf.empty() ? nullptr : &pair_buf,
                                          step_offset + stp + 1ULL);
                if ((stp + 1) % 500u == 0u || stp + 1 == num_steps) {
                    std::printf("[%s] step %zu/%zu lr=%.5f | Loss=%.3f RMSE=%.2f MAE=%.2f Slope=%.3f PairAcc=%.3f\n",
                                tag, stp + 1, num_steps, lr_cur, m.total_loss, m.rmse_discs,
                                m.mae_discs, m.batch_slope, m.pair_rank_acc);
                    std::fflush(stdout);
                }
            }
        };

        // 3. Phase 1: Linear Warm-Start
        const size_t steps_per_epoch = std::max<size_t>(1, train_indices.size() / bs);
        EoFmTrainConfig p1_cfg = cfg;
        p1_cfg.fm_enabled    = false;
        p1_cfg.apply_dropout = false;
        p1_cfg.lin_lr_mult   = 1.0f;

        if (cfg.phase1_epochs > 0) {
            const size_t p1_total = static_cast<size_t>(cfg.phase1_epochs) * steps_per_epoch;
            for (int ep = 0; ep < cfg.phase1_epochs; ++ep) {
                run_epoch_steps(steps_per_epoch, static_cast<size_t>(ep) * steps_per_epoch, p1_total,
                                p1_cfg, cfg.p1_lr_start, cfg.p1_lr_end, "Phase1");
                rep.phase1_val = evaluate_val_indices(ring, val_indices, val_pair_indices, p1_cfg);
                std::printf("[Phase1 Ep %d Val] MAE=%.3f mid20_30_MAE=%.3f ForkLeafRMSE=%.3f MeanSlopeErr=%.4f PairAcc=%.4f\n",
                            ep + 1, rep.phase1_val.overall_mae_discs, rep.phase1_val.mid20_30_mae,
                            rep.phase1_val.fork_leaf_rmse, rep.phase1_val.mean_slope_err, rep.phase1_val.pair_acc);
                std::fflush(stdout);
            }
        }

        // 4. Phase 2: Unlock EO-FM factors + snapshot best half-epoch checkpoint
        init_fm_factors(seed_ ^ 0xE0F52222ULL, cfg.min_fm_count, 0.02);
        adam_step_lin_ = 0;
        adam_step_fm_  = 0;
        std::fill(m_w_.begin(), m_w_.end(), 0.0f);
        std::fill(v_w_.begin(), v_w_.end(), 0.0f);
        std::fill(m_e_.begin(), m_e_.end(), 0.0f);
        std::fill(v_e_.begin(), v_e_.end(), 0.0f);
        std::fill(m_o_.begin(), m_o_.end(), 0.0f);
        std::fill(v_o_.begin(), v_o_.end(), 0.0f);
        std::fill(m_s2_.begin(), m_s2_.end(), 0.0f);
        std::fill(v_s2_.begin(), v_s2_.end(), 0.0f);
        std::fill(m_vm_mob_.begin(), m_vm_mob_.end(), 0.0f);
        std::fill(v_vm_mob_.begin(), v_vm_mob_.end(), 0.0f);
        std::fill(m_vm_pot_.begin(), m_vm_pot_.end(), 0.0f);
        std::fill(v_vm_pot_.begin(), v_vm_pot_.end(), 0.0f);
        std::fill(m_bias_.begin(), m_bias_.end(), 0.0f);
        std::fill(v_bias_.begin(), v_bias_.end(), 0.0f);

        EoFmTrainConfig p2_cfg = cfg;
        p2_cfg.fm_enabled    = true;
        p2_cfg.apply_dropout = true;
        p2_cfg.lin_lr_mult   = cfg.p2_lin_lr_ratio;

        struct MeanSnapshot {
            std::vector<float> w, e, o, s2, vm_mob, vm_pot, bias;
        } best_snap;
        double best_comp = 1e18;

        auto take_snapshot = [&](MeanSnapshot& sn) {
            sn.w = w_; sn.e = e_; sn.o = o_; sn.s2 = s2_;
            sn.vm_mob = vmob_mob_; sn.vm_pot = vmob_pot_; sn.bias = bias_;
        };
        auto restore_snapshot = [&](const MeanSnapshot& sn) {
            w_ = sn.w; e_ = sn.e; o_ = sn.o; s2_ = sn.s2;
            vmob_mob_ = sn.vm_mob; vmob_pot_ = sn.vm_pot; bias_ = sn.bias;
        };

        if (cfg.phase2_epochs > 0) {
            const size_t half_steps = std::max<size_t>(1, steps_per_epoch / 2u);
            const size_t p2_total   = static_cast<size_t>(cfg.phase2_epochs) * steps_per_epoch;
            size_t done_steps = 0;
            int eval_idx = 0;
            while (done_steps < p2_total) {
                const size_t chunk = std::min(half_steps, p2_total - done_steps);
                run_epoch_steps(chunk, done_steps, p2_total, p2_cfg, cfg.p2_lr_start, cfg.p2_lr_end, "Phase2");
                done_steps += chunk;
                ++eval_idx;
                const EoFmValReport vr = evaluate_val_indices(ring, val_indices, val_pair_indices, p2_cfg);
                std::printf("[Phase2 Eval #%d (step %zu/%zu) Val] MAE=%.3f mid20_30=%.3f ForkLeafRMSE=%.3f MeanSlopeErr=%.4f PairAcc=%.4f Comp=%.4f\n",
                            eval_idx, done_steps, p2_total,
                            vr.overall_mae_discs, vr.mid20_30_mae, vr.fork_leaf_rmse,
                            vr.mean_slope_err, vr.pair_acc, vr.composite_score);
                std::fflush(stdout);
                if (vr.composite_score < best_comp) {
                    best_comp = vr.composite_score;
                    rep.phase2_best_val = vr;
                    take_snapshot(best_snap);
                }
            }
            if (!best_snap.w.empty()) {
                restore_snapshot(best_snap);
                std::printf("[Phase2] Restored best checkpoint (mid20_30_MAE=%.3f, MAE=%.3f, PairAcc=%.4f)\n",
                            rep.phase2_best_val.mid20_30_mae, rep.phase2_best_val.overall_mae_discs,
                            rep.phase2_best_val.pair_acc);
            }
        }

        // 5. Phase 3: Unit-slope IRLS recalibration (with non-regression guard) + lossless FM gauge balance + Out-of-Fold Faithful sigma + .p2z export
        MeanSnapshot pre_recal_snap;
        take_snapshot(pre_recal_snap);
        recalibrate_unit_slopes(ring, val_indices, p2_cfg);
        EoFmValReport post_cal_val = evaluate_val_indices(ring, val_indices, val_pair_indices, p2_cfg);
        if (cfg.phase2_epochs > 0 && !best_snap.w.empty() &&
            rep.phase2_best_val.mean_slope_err < 0.03 &&
            (post_cal_val.composite_score > rep.phase2_best_val.composite_score ||
             post_cal_val.mid20_30_mae > rep.phase2_best_val.mid20_30_mae + 0.02)) {
            restore_snapshot(pre_recal_snap);
            std::printf("[Phase3 Unit-Slope Recal] SKIPPED (restored Phase2 Best: Comp %.4f vs %.4f, mid20_30 %.3f vs %.3f, MeanSlopeErr=%.4f)\n",
                        rep.phase2_best_val.composite_score, post_cal_val.composite_score,
                        rep.phase2_best_val.mid20_30_mae, post_cal_val.mid20_30_mae,
                        rep.phase2_best_val.mean_slope_err);
        } else {
            std::printf("[Phase3 Unit-Slope Recal Val] MAE=%.3f mid20_30=%.3f MaxSlopeErr=%.4f MeanSlopeErr=%.4f Slopes=[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f]\n",
                        post_cal_val.overall_mae_discs, post_cal_val.mid20_30_mae,
                        post_cal_val.max_slope_err, post_cal_val.mean_slope_err,
                        post_cal_val.bucket_slopes[0], post_cal_val.bucket_slopes[1], post_cal_val.bucket_slopes[2],
                        post_cal_val.bucket_slopes[3], post_cal_val.bucket_slopes[4], post_cal_val.bucket_slopes[5]);
        }
        balance_fm_gauges(cfg.min_fm_count, true);

        const auto [nll0, nll1] = train_faithful_sigma_oof(ring, val_indices, p2_cfg);
        std::printf("[Phase3 Frozen-Trunk OOF Sigma] Val Gaussian NLL: %.4f -> %.4f\n", nll0, nll1);
        print_weight_stats(cfg.min_fm_count);
        std::fflush(stdout);

        auto qw = export_quantized_weights(cfg.min_fm_count, true);
        std::vector<Sample32> qgate_samples;
        const size_t qstride = std::max<size_t>(1, val_indices.size() / 5000u);
        for (size_t k = 0; k < val_indices.size() && qgate_samples.size() < 5000u; k += qstride) {
            qgate_samples.push_back(ring.at(val_indices[k]));
        }
        const auto [q_rms, q_max] = verify_quantization_gate(qgate_samples, *qw, cfg.min_fm_count, true);
        rep.quant_rms_discs = q_rms;
        rep.quant_max_discs = q_max;
        rep.quant_passed    = (q_rms < 0.15);
        rep.saved           = qw->save_p2z(out_p2z_path);

        const auto t_end = std::chrono::steady_clock::now();
        rep.elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();
        std::printf("[Phase3 Export] QuantGate RMS=%.4f discs Max=%.4f discs (%s) | saved=%d -> %s (total=%.1fs)\n",
                    rep.quant_rms_discs, rep.quant_max_discs, rep.quant_passed ? "PASS" : "WARN",
                    rep.saved ? 1 : 0, out_p2z_path.c_str(), rep.elapsed_sec);
        std::fflush(stdout);
        return rep;
    }

    // Accessors for deterministic / FD tests
    const std::vector<float>& w() const noexcept { return w_; }
    const std::vector<float>& e() const noexcept { return e_; }
    const std::vector<float>& o() const noexcept { return o_; }
    const std::vector<float>& s2() const noexcept { return s2_; }
    const std::vector<float>& vmob_mob() const noexcept { return vmob_mob_; }
    const std::vector<float>& vmob_pot() const noexcept { return vmob_pot_; }
    const std::vector<float>& bias() const noexcept { return bias_; }
    const std::vector<float>& var_fp() const noexcept { return var_fp_; }
    std::vector<float>& mut_w() noexcept { return w_; }
    std::vector<float>& mut_e() noexcept { return e_; }
    std::vector<float>& mut_o() noexcept { return o_; }
    std::vector<float>& mut_s2() noexcept { return s2_; }
    std::vector<float>& mut_vmob_mob() noexcept { return vmob_mob_; }
    std::vector<float>& mut_vmob_pot() noexcept { return vmob_pot_; }
    std::vector<float>& mut_bias() noexcept { return bias_; }
    uint32_t num_s1_d4() const noexcept { return n_s1_d4_; }
    uint32_t num_s1_gz2() const noexcept { return n_s1_gz2_; }
    uint32_t num_s2_d4() const noexcept { return n_s2_d4_; }

private:
    static CanonTables build_canon_tables() {
        const auto& tbl = EvalT::tables();
        uint32_t pow3_arr[11];
        pow3_arr[0] = 1;
        for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;

        CanonTables ct;
        ct.s1_d4_canon.assign(kS1States, 0u);
        ct.s1_gz2_canon.assign(kS1States, 0u);
        ct.s1_gz2_sign.assign(kS1States, 0);
        ct.s2_d4_canon.assign(kS2States, 0u);

        uint32_t next_s1_d4  = 0u;
        uint32_t next_s1_gz2 = 0u;
        uint32_t next_s2_d4  = 0u;

        for (int tid = 0; tid < kNumTypes; ++tid) {
            const auto& ts = tbl.types[static_cast<size_t>(tid)];
            const int k = ts.num_cells;
            const uint32_t sc = ts.state_count;
            const uint32_t max_i = sc - 1u;
            std::vector<uint8_t> digits(static_cast<size_t>(k), 0);

            auto min_orbit = [&](uint32_t s) noexcept -> uint32_t {
                uint32_t tmp = s;
                for (int i = 0; i < k; ++i) {
                    digits[static_cast<size_t>(i)] = static_cast<uint8_t>(tmp % 3u);
                    tmp /= 3u;
                }
                uint32_t canon = s;
                for (int si = 1; si < ts.num_stab; ++si) {
                    uint32_t ps = 0;
                    for (int i = 0; i < k; ++i) {
                        ps += static_cast<uint32_t>(digits[ts.stab_perms[si][i]]) * pow3_arr[i];
                    }
                    if (ps < canon) canon = ps;
                }
                return canon;
            };

            if (ts.stage_group == 0) {
                std::vector<uint32_t> local_d4(sc, 0u);
                std::vector<uint32_t> local_gz2(sc, 0u);
                for (uint32_t s = 0; s < sc; ++s) {
                    const uint32_t cp = min_orbit(s);
                    if (cp == s) local_d4[s] = next_s1_d4++;
                    ct.s1_d4_canon[ts.table_offset + s] = local_d4[cp];

                    const uint32_t cn = min_orbit(max_i - s);
                    const uint32_t c_min = (cp < cn) ? cp : cn;
                    if (s == c_min) local_gz2[s] = next_s1_gz2++;
                    ct.s1_gz2_canon[ts.table_offset + s] = local_gz2[c_min];
                    ct.s1_gz2_sign[ts.table_offset + s]  = (cp == cn) ? int8_t{0} : ((cp < cn) ? int8_t{1} : int8_t{-1});
                }
            } else {
                std::vector<uint32_t> local_d4(sc, 0u);
                for (uint32_t s = 0; s < sc; ++s) {
                    const uint32_t cp = min_orbit(s);
                    if (cp == s) local_d4[s] = next_s2_d4++;
                    ct.s2_d4_canon[ts.table_offset + s] = local_d4[cp];
                }
            }
        }
        ct.num_s1_d4  = next_s1_d4;
        ct.num_s1_gz2 = next_s1_gz2;
        ct.num_s2_d4  = next_s2_d4;
        return ct;
    }

    double eval_fp32_with_eb_ref(uint64_t P, uint64_t O, int ply, int min_fm_count) const noexcept {
        const int ply_c = std::clamp(ply, 0, kNumPlies - 1);
        const int st    = EvalT::stage_for_ply(ply_c);
        const auto& tbl = EvalT::tables();
        const auto& ct  = canon_tables();

        uint8_t trit[64];
        for (int sq = 0; sq < 64; ++sq) {
            const uint64_t bit = 1ULL << sq;
            trit[sq] = (O & bit) ? 2u : ((P & bit) ? 0u : 1u);
        }

        const size_t w_base  = static_cast<size_t>(st) * n_s1_d4_;
        const size_t gz_base = static_cast<size_t>(st) * n_s1_gz2_;
        const size_t s2_base = static_cast<size_t>(st) * n_s2_d4_;
        const size_t vm_base = static_cast<size_t>(st) * kVmobStride;

        double total = static_cast<double>(bias_[static_cast<size_t>(st)]);
        double E[6]{}, O_acc[6]{}, self[6]{};

        for (int p = 0; p < kNumS1Inst; ++p) {
            const auto& ps = tbl.pats[static_cast<size_t>(p)];
            uint32_t raw_idx = 0, mul = 1;
            for (int i = 0; i < ps.num_cells; ++i) {
                raw_idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                mul *= 3u;
            }
            const uint32_t goff = ps.table_offset + raw_idx;
            const uint32_t d4c  = ct.s1_d4_canon[goff];
            const uint32_t gzc  = ct.s1_gz2_canon[goff];
            const int8_t   sgn  = ct.s1_gz2_sign[goff];
            const uint32_t nw   = cnt_s1_d4_[w_base + d4c];
            const double   ebw  = (nw > 0u) ? (static_cast<double>(nw) / (static_cast<double>(nw) + 8.0)) : 1.0;
            total += static_cast<double>(w_[w_base + d4c]) * ebw;

            const uint32_t ngz = cnt_s1_gz2_[gz_base + gzc];
            if (ngz >= static_cast<uint32_t>(min_fm_count)) {
                const double ebv = std::sqrt(static_cast<double>(ngz) / (static_cast<double>(ngz) + 25.0));
                const size_t eo_off = (gz_base + gzc) * 6u;
                for (int d = 0; d < 6; ++d) {
                    const double ev = static_cast<double>(e_[eo_off + d]) * ebv;
                    const double ov = static_cast<double>(o_[eo_off + d]) * ebv * static_cast<double>(sgn);
                    E[d]     += ev;
                    O_acc[d] += ov;
                    self[d]  += ev * ov;
                }
            }
        }
        for (int d = 0; d < 6; ++d) total += E[d] * O_acc[d] - self[d];

        constexpr uint64_t kCornerMask = 0x8100000000000081ULL;
        const uint64_t mP = bb::get_moves(P, O), mO = bb::get_moves(O, P), Ebb = ~(P | O);
        const uint64_t potP = eval::dilate8(O) & Ebb, potO = eval::dilate8(P) & Ebb;
        const int idx_mP = std::min(bb::popcount(mP), 31), idx_mO = std::min(bb::popcount(mO), 31);
        const int idx_pP = std::min(bb::popcount(potP) + bb::popcount(mP & kCornerMask) * 2, 31);
        const int idx_pO = std::min(bb::popcount(potO) + bb::popcount(mO & kCornerMask) * 2, 31);
        total += static_cast<double>(vmob_mob_[vm_base + static_cast<size_t>(idx_mP * kVmobBins + idx_mO)]);
        total += static_cast<double>(vmob_pot_[vm_base + static_cast<size_t>(idx_pP * kVmobBins + idx_pO)]);

        for (int p = 0; p < kNumS2Inst; ++p) {
            const auto& ps = tbl.pats[static_cast<size_t>(kNumS1Inst + p)];
            uint32_t raw_idx = 0, mul = 1;
            for (int i = 0; i < ps.num_cells; ++i) {
                raw_idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                mul *= 3u;
            }
            const uint32_t d4c = ct.s2_d4_canon[ps.table_offset + raw_idx];
            const uint32_t nw  = cnt_s2_d4_[s2_base + d4c];
            const double   ebw = (nw > 0u) ? (static_cast<double>(nw) / (static_cast<double>(nw) + 8.0)) : 1.0;
            total += static_cast<double>(s2_[s2_base + d4c]) * ebw;
        }
        return total;
    }

    void print_weight_stats(int min_fm_count = 15) const {
        std::printf("[EoFmTrainer Weight Stats] Stage | w_rms/max | s2_rms/max | vm_rms/max | vp_rms/max | fm_rms/max | bias\n");
        for (int st = 0; st < kNumStages; ++st) {
            const size_t w_beg  = static_cast<size_t>(st) * n_s1_d4_;
            const size_t gz_beg = static_cast<size_t>(st) * n_s1_gz2_;
            const size_t s2_beg = static_cast<size_t>(st) * n_s2_d4_;
            const size_t vm_beg = static_cast<size_t>(st) * kVmobStride;
            auto rms_max = [](const float* p, size_t n, const uint32_t* cnt, uint32_t min_cnt) -> std::pair<double, double> {
                double sq = 0.0, mx = 0.0;
                size_t active = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (cnt != nullptr && cnt[i] < min_cnt) continue;
                    const double v = static_cast<double>(p[i]);
                    const double av = std::abs(v);
                    sq += v * v;
                    if (av > mx) mx = av;
                    ++active;
                }
                return {active ? std::sqrt(sq / static_cast<double>(active)) : 0.0, mx};
            };
            const auto [wr, wm]   = rms_max(w_.data() + w_beg, n_s1_d4_, cnt_s1_d4_.data() + w_beg, 1u);
            const auto [s2r, s2m] = rms_max(s2_.data() + s2_beg, n_s2_d4_, cnt_s2_d4_.data() + s2_beg, 1u);
            const auto [vmr, vmm] = rms_max(vmob_mob_.data() + vm_beg, kVmobStride, nullptr, 0u);
            const auto [vpr, vpm] = rms_max(vmob_pot_.data() + vm_beg, kVmobStride, nullptr, 0u);
            double fsq = 0.0, fmx = 0.0;
            size_t fact = 0;
            for (uint32_t g = 0; g < n_s1_gz2_; ++g) {
                if (cnt_s1_gz2_[gz_beg + g] < static_cast<uint32_t>(min_fm_count)) continue;
                const size_t off = (gz_beg + g) * 6u;
                for (int d = 0; d < 6; ++d) {
                    const double ve = std::abs(static_cast<double>(e_[off + d]));
                    const double vo = std::abs(static_cast<double>(o_[off + d]));
                    fsq += ve * ve + vo * vo;
                    fmx = std::max(fmx, std::max(ve, vo));
                    fact += 2u;
                }
            }
            const double fmr = fact ? std::sqrt(fsq / static_cast<double>(fact)) : 0.0;
            std::printf("  st=%2d | %.3f/%.2f | %.3f/%.2f | %.3f/%.2f | %.3f/%.2f | %.3f/%.2f | %+.3f\n",
                        st, wr, wm, s2r, s2m, vmr, vmm, vpr, vpm, fmr, fmx,
                        static_cast<double>(bias_[static_cast<size_t>(st)]));
        }
    }

    void backward_from_cache(const ForwardCache& fc, double g_full,
                             const EoFmTrainConfig& cfg, ThreadGrad& tw,
                             double g_g2 = 0.0, double g_s1 = 0.0) const noexcept {
        const double g_s2_in = g_full;
        const double g_vm_in = g_full + g_g2;
        const double g_s1_in = g_full + g_g2 + g_s1;
        if (g_s2_in == 0.0 && g_vm_in == 0.0 && g_s1_in == 0.0) return;

        const uint32_t w_base  = static_cast<uint32_t>(fc.st) * n_s1_d4_;
        const uint32_t gz_base = static_cast<uint32_t>(fc.st) * n_s1_gz2_;
        const uint32_t s2_base = static_cast<uint32_t>(fc.st) * n_s2_d4_;
        const uint32_t vm_base = static_cast<uint32_t>(fc.st) * kVmobStride;

        if (g_vm_in != 0.0) {
            const float gf_vm = static_cast<float>(g_vm_in);
            tw.g_vm_mob.push_back(SparseKV{vm_base + fc.vm_mob_idx, gf_vm});
            tw.g_vm_pot.push_back(SparseKV{vm_base + fc.vm_pot_idx, gf_vm});
        }

        if (g_s2_in != 0.0) {
            const float gf_s2 = static_cast<float>(g_s2_in);
            for (int p = 0; p < kNumS2Inst; ++p) {
                tw.g_s2.push_back(SparseKV{s2_base + fc.s2_d4[p], gf_s2});
            }
        }

        if (g_s1_in != 0.0) {
            const float gf_s1 = static_cast<float>(g_s1_in);
            tw.g_bias[static_cast<size_t>(fc.st)] += g_s1_in;
            for (int p = 0; p < kNumS1Inst; ++p) {
                tw.g_w.push_back(SparseKV{w_base + fc.s1_d4[p], gf_s1});
            }

            if (cfg.fm_enabled) {
                for (int p = 0; p < kNumS1Inst; ++p) {
                    const float mk = fc.pat_mask[p];
                    if (mk == 0.0f) continue;
                    const uint32_t eo_base = (gz_base + fc.s1_gz2[p]) * 6u;
                    const double sgn = static_cast<double>(fc.s1_sgn[p]);
                    const double mk_d = static_cast<double>(mk);
                    for (int d = 0; d < 6; ++d) {
                        const float cm = fc.ch_mask[d];
                        if (cm == 0.0f) continue;
                        const double g_ch = g_s1_in * static_cast<double>(cm);
                        const double ev = static_cast<double>(e_[eo_base + static_cast<size_t>(d)]);
                        const double ov = static_cast<double>(o_[eo_base + static_cast<size_t>(d)]);
                        const float ge = static_cast<float>(g_ch * mk_d * (fc.O[d] - mk_d * sgn * ov));
                        const float go = static_cast<float>(g_ch * mk_d * sgn * (fc.E[d] - mk_d * ev));
                        tw.g_e.push_back(SparseKV{eo_base + static_cast<uint32_t>(d), ge});
                        if (sgn != 0.0) {
                            tw.g_o.push_back(SparseKV{eo_base + static_cast<uint32_t>(d), go});
                        }
                    }
                }
            }
        }
    }

    void ensure_workspace(int active_threads) {
        if (static_cast<int>(work_.size()) < active_threads) {
            work_.resize(static_cast<size_t>(active_threads));
        }
        if (static_cast<int>(pair_work_.size()) < active_threads) {
            pair_work_.resize(static_cast<size_t>(active_threads));
        }
    }

    template <typename Vec>
    static void collect_shard_kv(const std::vector<ThreadGrad>& wlist,
                                 const std::vector<ThreadGrad>& plist,
                                 bool has_pairs, int active_threads,
                                 Vec ThreadGrad::* member,
                                 uint32_t stride_per_canon,
                                 int shard_id,
                                 std::vector<SparseKV>& out) {
        out.clear();
        for (int t = 0; t < active_threads; ++t) {
            for (const auto& kv : (wlist[static_cast<size_t>(t)].*member)) {
                if (static_cast<int>((kv.key / stride_per_canon) & 3u) == shard_id) {
                    out.push_back(kv);
                }
            }
            if (has_pairs) {
                for (const auto& kv : (plist[static_cast<size_t>(t)].*member)) {
                    if (static_cast<int>((kv.key / stride_per_canon) & 3u) == shard_id) {
                        out.push_back(kv);
                    }
                }
            }
        }
        std::sort(out.begin(), out.end(), [](const SparseKV& a, const SparseKV& b) {
            return a.key < b.key;
        });
    }

    void apply_sharded_updates(int active_threads, const EoFmTrainConfig& cfg, bool has_pairs) {
        ++adam_step_lin_;
        const float b1      = cfg.beta1;
        const float b2      = cfg.beta2;
        const float bc1_lin = 1.0f - std::pow(b1, static_cast<float>(adam_step_lin_));
        const float bc2_lin = 1.0f - std::pow(b2, static_cast<float>(adam_step_lin_));
        if (cfg.fm_enabled) ++adam_step_fm_;
        const float bc1_fm  = cfg.fm_enabled ? (1.0f - std::pow(b1, static_cast<float>(adam_step_fm_))) : 1.0f;
        const float bc2_fm  = cfg.fm_enabled ? (1.0f - std::pow(b2, static_cast<float>(adam_step_fm_))) : 1.0f;
        const float lr_fm   = cfg.lr;
        const float lr_lin  = cfg.lr * cfg.lin_lr_mult;

        // Dense bias update (22 params)
        for (int st = 0; st < kNumStages; ++st) {
            double g = 0.0;
            for (int t = 0; t < active_threads; ++t) {
                g += work_[static_cast<size_t>(t)].g_bias[static_cast<size_t>(st)];
                if (has_pairs) g += pair_work_[static_cast<size_t>(t)].g_bias[static_cast<size_t>(st)];
            }
            if (g == 0.0) continue;
            const float gf = static_cast<float>(g);
            float& m = m_bias_[static_cast<size_t>(st)];
            float& v = v_bias_[static_cast<size_t>(st)];
            m = b1 * m + (1.0f - b1) * gf;
            v = b2 * v + (1.0f - b2) * gf * gf;
            bias_[static_cast<size_t>(st)] -= lr_lin * (m / bc1_lin) / (std::sqrt(v / bc2_lin) + cfg.eps);
        }

        // Snapshot weights only for same-parity Laplacian? With canon-sharded staging,
        // wait: w_[k] could be read by st+2 when st already updated unless we collect deltas first!
        // Simple & 100% deterministic solution: compute smooth terms directly during merge using a small local delta check?
        // Actually reading current weights before any update: we update st in a single pass using pre-update value or
        // simply evaluate g_adj cleanly on old values before mutating each array inside its shard!
        const int num_shards = 4;
        std::vector<std::vector<SparseKV>> s_w(4), s_s2(4), s_vm(4), s_vp(4), s_e(4), s_o(4);
        auto prep_shard = [&](int sh) {
            // Note: shard_key = canon_id % 4 (where k = st * N + cid), wait:
            // If we shard by `canon_id % 4`, we need modulo `N` to get `cid`, or simply check `(k % N) & 3 == sh`!
            auto collect_mod = [&](auto member, uint32_t stage_N, std::vector<SparseKV>& dst) {
                dst.clear();
                for (int t = 0; t < active_threads; ++t) {
                    for (const auto& kv : (work_[static_cast<size_t>(t)].*member)) {
                        const uint32_t cid = kv.key % stage_N;
                        if (static_cast<int>(cid & 3u) == sh) dst.push_back(kv);
                    }
                    if (has_pairs) {
                        for (const auto& kv : (pair_work_[static_cast<size_t>(t)].*member)) {
                            const uint32_t cid = kv.key % stage_N;
                            if (static_cast<int>(cid & 3u) == sh) dst.push_back(kv);
                        }
                    }
                }
                std::sort(dst.begin(), dst.end(), [](const SparseKV& a, const SparseKV& b) {
                    return a.key < b.key;
                });
            };
            collect_mod(&ThreadGrad::g_w,      n_s1_d4_,       s_w[static_cast<size_t>(sh)]);
            collect_mod(&ThreadGrad::g_s2,     n_s2_d4_,       s_s2[static_cast<size_t>(sh)]);
            collect_mod(&ThreadGrad::g_vm_mob, kVmobStride,    s_vm[static_cast<size_t>(sh)]);
            collect_mod(&ThreadGrad::g_vm_pot, kVmobStride,    s_vp[static_cast<size_t>(sh)]);
            if (cfg.fm_enabled) {
                collect_mod(&ThreadGrad::g_e, n_s1_gz2_ * 6u, s_e[static_cast<size_t>(sh)]);
                collect_mod(&ThreadGrad::g_o, n_s1_gz2_ * 6u, s_o[static_cast<size_t>(sh)]);
            }
        };

        auto run_shard = [&](int sh) {
            prep_shard(sh);

            struct SmoothCoal {
                uint32_t key;
                float    val;
                float    avg_nbr;
                bool     has_nbr;
            };

            // Stage-exact Freq-AdamW updater + post-Adam Decoupled Same-Parity Smoothing
            // (reads pre-update neighbor average before mutating param -> batch-exact & race-free!)
            auto update_linear_vec = [&](const std::vector<SparseKV>& grad_vec,
                                         std::vector<float>& param,
                                         std::vector<float>& m_vec,
                                         std::vector<float>& v_vec,
                                         const std::vector<uint32_t>* cnt_ptr,
                                         uint32_t stage_N,
                                         float lr_val,
                                         float smooth_alpha,
                                         float max_abs,
                                         double fixed_wd = -1.0) {
                // Coalesce pure data gradients & snapshot pre-update same-parity neighbor average
                std::vector<SmoothCoal> coal;
                coal.reserve(grad_vec.size());
                size_t pos = 0;
                while (pos < grad_vec.size()) {
                    const uint32_t k = grad_vec[pos].key;
                    double gs = grad_vec[pos].val;
                    ++pos;
                    while (pos < grad_vec.size() && grad_vec[pos].key == k) {
                        gs += grad_vec[pos].val;
                        ++pos;
                    }
                    double nbr_sum = 0.0;
                    int nbr_cnt = 0;
                    if (smooth_alpha > 0.0f) {
                        const uint32_t st  = k / stage_N;
                        const uint32_t cid = k - st * stage_N;
                        if (st >= 2u) {
                            nbr_sum += static_cast<double>(param[(st - 2u) * stage_N + cid]);
                            ++nbr_cnt;
                        }
                        if (st + 2u < static_cast<uint32_t>(kNumStages)) {
                            nbr_sum += static_cast<double>(param[(st + 2u) * stage_N + cid]);
                            ++nbr_cnt;
                        }
                    }
                    const float avg_nbr = (nbr_cnt > 0) ? static_cast<float>(nbr_sum / static_cast<double>(nbr_cnt)) : 0.0f;
                    coal.push_back(SmoothCoal{k, static_cast<float>(gs), avg_nbr, nbr_cnt > 0});
                }
                for (const auto& kv : coal) {
                    const uint32_t k = kv.key;
                    const float g    = kv.val;
                    float& mp = m_vec[k];
                    float& vp = v_vec[k];
                    mp = b1 * mp + (1.0f - b1) * g;
                    vp = b2 * vp + (1.0f - b2) * g * g;
                    const float mhat = mp / bc1_lin;
                    const float vhat = vp / bc2_lin;
                    double wd = (fixed_wd >= 0.0) ? fixed_wd : 1e-4;
                    if (fixed_wd < 0.0 && cnt_ptr != nullptr) {
                        const double n = static_cast<double>((*cnt_ptr)[k]);
                        wd = 1e-4 * std::sqrt(200.0 / (n + 10.0));
                    }
                    float updated = param[k] * static_cast<float>(1.0 - static_cast<double>(lr_val) * wd)
                                  - lr_val * mhat / (std::sqrt(vhat) + cfg.eps);
                    if (smooth_alpha > 0.0f && kv.has_nbr) {
                        updated -= lr_val * smooth_alpha * (updated - kv.avg_nbr);
                    }
                    param[k] = std::clamp(updated, -max_abs, max_abs);
                }
            };

            auto update_fm_vec = [&](const std::vector<SparseKV>& grad_vec,
                                     std::vector<float>& param,
                                     std::vector<float>& m_vec,
                                     std::vector<float>& v_vec) {
                const uint32_t stage_N = n_s1_gz2_ * 6u;
                std::vector<SmoothCoal> coal;
                coal.reserve(grad_vec.size());
                size_t pos = 0;
                while (pos < grad_vec.size()) {
                    const uint32_t k = grad_vec[pos].key;
                    double gs = grad_vec[pos].val;
                    ++pos;
                    while (pos < grad_vec.size() && grad_vec[pos].key == k) {
                        gs += grad_vec[pos].val;
                        ++pos;
                    }
                    double nbr_sum = 0.0;
                    int nbr_cnt = 0;
                    if (cfg.smooth_alpha_fm > 0.0f) {
                        const uint32_t st  = k / stage_N;
                        const uint32_t cid = k - st * stage_N;
                        if (st >= 2u) {
                            nbr_sum += static_cast<double>(param[(st - 2u) * stage_N + cid]);
                            ++nbr_cnt;
                        }
                        if (st + 2u < static_cast<uint32_t>(kNumStages)) {
                            nbr_sum += static_cast<double>(param[(st + 2u) * stage_N + cid]);
                            ++nbr_cnt;
                        }
                    }
                    const float avg_nbr = (nbr_cnt > 0) ? static_cast<float>(nbr_sum / static_cast<double>(nbr_cnt)) : 0.0f;
                    coal.push_back(SmoothCoal{k, static_cast<float>(gs), avg_nbr, nbr_cnt > 0});
                }
                for (const auto& kv : coal) {
                    const uint32_t k     = kv.key;
                    const uint32_t gz_k  = k / 6u;
                    const uint32_t n_occ = cnt_s1_gz2_[gz_k];
                    if (n_occ < static_cast<uint32_t>(cfg.min_fm_count)) {
                        param[k] = 0.0f;
                        continue;
                    }
                    const float g = kv.val;
                    float& mp = m_vec[k];
                    float& vp = v_vec[k];
                    mp = b1 * mp + (1.0f - b1) * g;
                    vp = b2 * vp + (1.0f - b2) * g * g;
                    const float mhat = mp / bc1_fm;
                    const float vhat = vp / bc2_fm;
                    const double wd  = 8e-4 * std::pow(200.0 / (static_cast<double>(n_occ) + 5.0), 0.85) + 2e-4;
                    float updated = param[k] * static_cast<float>(1.0 - static_cast<double>(lr_fm) * wd)
                                  - lr_fm * mhat / (std::sqrt(vhat) + cfg.eps);
                    if (cfg.smooth_alpha_fm > 0.0f && kv.has_nbr) {
                        updated -= lr_fm * cfg.smooth_alpha_fm * (updated - kv.avg_nbr);
                    }
                    param[k] = std::clamp(updated, -0.85f, 0.85f);
                }
            };

            const size_t s = static_cast<size_t>(sh);
            update_linear_vec(s_w[s],  w_,        m_w_,      v_w_,      &cnt_s1_d4_, n_s1_d4_,    lr_lin, cfg.smooth_alpha_lin, 12.0f, -1.0);
            update_linear_vec(s_s2[s], s2_,       m_s2_,     v_s2_,     &cnt_s2_d4_, n_s2_d4_,    lr_lin, cfg.smooth_alpha_lin, 15.0f, -1.0);
            update_linear_vec(s_vm[s], vmob_mob_, m_vm_mob_, v_vm_mob_, nullptr,     kVmobStride, lr_lin, cfg.smooth_alpha_lin, 15.5f, 5e-4);
            update_linear_vec(s_vp[s], vmob_pot_, m_vm_pot_, v_vm_pot_, nullptr,     kVmobStride, lr_lin, cfg.smooth_alpha_lin, 15.5f, 5e-4);
            if (cfg.fm_enabled) {
                update_fm_vec(s_e[s], e_, m_e_, v_e_);
                update_fm_vec(s_o[s], o_, m_o_, v_o_);
            }
        };

        if (active_threads == 1) {
            for (int sh = 0; sh < num_shards; ++sh) run_shard(sh);
        } else {
            std::vector<std::thread> ths;
            ths.reserve(num_shards);
            for (int sh = 0; sh < num_shards; ++sh) ths.emplace_back(run_shard, sh);
            for (auto& th : ths) th.join();
        }
    }

    uint64_t seed_    = 0xE6B00001ULL;
    uint32_t n_s1_d4_  = 0;
    uint32_t n_s1_gz2_ = 0;
    uint32_t n_s2_d4_  = 0;
    uint64_t adam_step_lin_ = 0;
    uint64_t adam_step_fm_  = 0;

    std::vector<float> w_, m_w_, v_w_;
    std::vector<float> e_, m_e_, v_e_;
    std::vector<float> o_, m_o_, v_o_;
    std::vector<float> s2_, m_s2_, v_s2_;
    std::vector<float> vmob_mob_, m_vm_mob_, v_vm_mob_;
    std::vector<float> vmob_pot_, m_vm_pot_, v_vm_pot_;
    std::vector<float> bias_, m_bias_, v_bias_;
    std::vector<float> var_fp_, m_var_, v_var_;

    std::vector<uint32_t> cnt_s1_d4_;
    std::vector<uint32_t> cnt_s1_gz2_;
    std::vector<uint32_t> cnt_s2_d4_;

    std::vector<ThreadGrad> work_;
    std::vector<ThreadGrad> pair_work_;
};

} // namespace p2c::train
