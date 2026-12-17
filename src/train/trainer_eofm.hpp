#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/thread_pool.hpp"
#include "core/types.hpp"
#include "eval/eval_common.hpp"
#include "eval/eval_eofm.hpp"
#include "train/quantize.hpp"
#include "train/ring_buffer.hpp"
#include "train/trainer.hpp"

namespace p2c::train {

// -----------------------------------------------------------------------------
// Phase E8-A: P2-HPF-EOFM (Hierarchical Residual + Sub-Tuple EO-FM Trainer)
//   - 3-level stage hierarchy: Global-1 + Coarse-6 + Fine-22 (zero inference overhead)
//   - Spatial sub-tuple sharing:
//       * Stage-1: Edge+2X & Edge+2C -> shared Edge8; Corner3x3 -> Corner8
//       * Stage-2: Corner2x5 -> Corner2x4; Corner3x3+Diag -> Corner3x3; Corner10_tri -> Corner8_tri
//   - Exact independent G x Z_2 sign alignment between parent & sub-tuple
//   - Hierarchical Decoupled Weight Decay + Ordered-ARD on FM dims 0..5
//   - Smooth Hierarchical EB shrinkage + Lossless Gauge Balance + Method B self-interaction
//   - Hierarchical Epistemic Bonus on OOF Faithful sigma `var` (0.0% var==0)
//   - 3-stage curriculum (Phase 1 -> Phase 2a -> Phase 2b) + Hybrid EMA/SWA
// -----------------------------------------------------------------------------

struct EoFmTrainConfig {
    int      batch_size       = 2048;
    int      pairs_per_step   = 256;
    int      num_threads      = 4;
    int      phase1_epochs    = 2;
    int      phase2_epochs    = 6;
    int      phase2a_epochs   = 2;
    int      phase2b_epochs   = 4;
    int      sigma_epochs     = 8;
    float    p1_lr_start      = 0.030f;
    float    p1_lr_end        = 0.005f;
    float    p2_lr_start      = 0.015f;
    float    p2_lr_end        = 0.001f;
    float    p2_lin_lr_ratio  = 0.50f;
    float    beta1            = 0.9f;
    float    beta2            = 0.999f;
    float    eps              = 1e-8f;
    int      min_fm_count     = 0;
    float    pat_dropout      = 0.08f;
    float    dim_dropout      = 0.15f;
    float    smooth_alpha_lin = 0.02f;
    float    smooth_alpha_fm  = 0.04f;
    float    aux_s1_loss_w    = 0.08f;
    float    aux_g2_loss_w    = 0.05f;
    float    pair_loss_w      = 0.80f;
    float    recent_ratio     = 0.0f;
    uint64_t recent_window    = 0ULL;
    bool     fm_enabled       = false;
    bool     fm_fine_enabled  = true;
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
    static constexpr int kNumCoarse   = 6;
    static constexpr int kNumTypes    = EvalT::kNumTypes;
    static constexpr int kNumS1Inst   = EvalT::kNumS1Inst;
    static constexpr int kNumS2Inst   = EvalT::kNumS2Inst;
    static constexpr int kNumPatterns = EvalT::kNumPatterns;
    static constexpr int kS1States    = EvalT::kS1States;
    static constexpr int kS2States    = EvalT::kS2States;
    static constexpr int kVmobBins    = EvalT::kVmobBins;
    static constexpr int kVmobStride  = kVmobBins * kVmobBins; // 1024
    static constexpr uint32_t kInvalidSub = std::numeric_limits<uint32_t>::max();

    static constexpr int coarse_of(int st) noexcept {
        if (st <= 1)  return 0;
        if (st <= 3)  return 1;
        if (st <= 7)  return 2;
        if (st <= 13) return 3;
        if (st <= 19) return 4;
        return 5;
    }

    struct CanonTables {
        uint32_t num_s1_d4      = 0;
        uint32_t num_s1_gz2     = 0;
        uint32_t num_s2_d4      = 0;
        uint32_t num_s1_sub_d4  = 0;
        uint32_t num_s1_sub_gz2 = 0;
        uint32_t num_s2_sub_d4  = 0;

        std::vector<uint32_t> s1_d4_canon;       // [kS1States] -> [0, num_s1_d4)
        std::vector<uint32_t> s1_gz2_canon;      // [kS1States] -> [0, num_s1_gz2)
        std::vector<int8_t>   s1_gz2_sign;       // [kS1States] -> {-1, 0, +1}
        std::vector<uint32_t> s2_d4_canon;       // [kS2States] -> [0, num_s2_d4)

        std::vector<uint32_t> s1_sub_d4_canon;   // [kS1States] -> [0, num_s1_sub_d4) or kInvalidSub
        std::vector<uint32_t> s1_sub_gz2_canon;  // [kS1States] -> [0, num_s1_sub_gz2) or kInvalidSub
        std::vector<int8_t>   s1_sub_gz2_sign;   // [kS1States] -> {-1, 0, +1}
        std::vector<uint32_t> s2_sub_d4_canon;   // [kS2States] -> [0, num_s2_sub_d4) or kInvalidSub
    };

    static const CanonTables& canon_tables() {
        static const CanonTables ct = build_canon_tables();
        return ct;
    }

    explicit EoFmTrainer(uint64_t seed = 0xE6B00001ULL) : seed_(seed) {
        const auto& ct = canon_tables();
        n_s1_d4_      = ct.num_s1_d4;
        n_s1_gz2_     = ct.num_s1_gz2;
        n_s2_d4_      = ct.num_s2_d4;
        n_s1_sub_d4_  = ct.num_s1_sub_d4;
        n_s1_sub_gz2_ = ct.num_s1_sub_gz2;
        n_s2_sub_d4_  = ct.num_s2_sub_d4;

        auto alloc_zero = [](std::vector<float>& p, std::vector<float>& m, std::vector<float>& v,
                             std::vector<uint16_t>& t, size_t sz) {
            p.assign(sz, 0.0f); m.assign(sz, 0.0f); v.assign(sz, 0.0f);
            t.assign(sz, static_cast<uint16_t>(0));
        };

        // Stage-1 Linear (w)
        alloc_zero(w_glob_,     m_w_glob_,     v_w_glob_,     t_w_glob_,     n_s1_d4_);
        alloc_zero(w_c6_,       m_w_c6_,       v_w_c6_,       t_w_c6_,       static_cast<size_t>(kNumCoarse) * n_s1_d4_);
        alloc_zero(w_fine_,     m_w_fine_,     v_w_fine_,     t_w_fine_,     static_cast<size_t>(kNumStages) * n_s1_d4_);
        alloc_zero(w_sub_glob_, m_w_sub_glob_, v_w_sub_glob_, t_w_sub_glob_, n_s1_sub_d4_);
        alloc_zero(w_sub_c6_,   m_w_sub_c6_,   v_w_sub_c6_,   t_w_sub_c6_,   static_cast<size_t>(kNumCoarse) * n_s1_sub_d4_);

        // Stage-1 EO-FM (e, o)
        alloc_zero(e_glob_,     m_e_glob_,     v_e_glob_,     t_e_glob_,     static_cast<size_t>(n_s1_gz2_) * 6u);
        alloc_zero(e_c6_,       m_e_c6_,       v_e_c6_,       t_e_c6_,       static_cast<size_t>(kNumCoarse) * n_s1_gz2_ * 6u);
        alloc_zero(e_fine_,     m_e_fine_,     v_e_fine_,     t_e_fine_,     static_cast<size_t>(kNumStages) * n_s1_gz2_ * 6u);
        alloc_zero(e_sub_glob_, m_e_sub_glob_, v_e_sub_glob_, t_e_sub_glob_, static_cast<size_t>(n_s1_sub_gz2_) * 6u);
        alloc_zero(e_sub_c6_,   m_e_sub_c6_,   v_e_sub_c6_,   t_e_sub_c6_,   static_cast<size_t>(kNumCoarse) * n_s1_sub_gz2_ * 6u);

        alloc_zero(o_glob_,     m_o_glob_,     v_o_glob_,     t_o_glob_,     static_cast<size_t>(n_s1_gz2_) * 6u);
        alloc_zero(o_c6_,       m_o_c6_,       v_o_c6_,       t_o_c6_,       static_cast<size_t>(kNumCoarse) * n_s1_gz2_ * 6u);
        alloc_zero(o_fine_,     m_o_fine_,     v_o_fine_,     t_o_fine_,     static_cast<size_t>(kNumStages) * n_s1_gz2_ * 6u);
        alloc_zero(o_sub_glob_, m_o_sub_glob_, v_o_sub_glob_, t_o_sub_glob_, static_cast<size_t>(n_s1_sub_gz2_) * 6u);
        alloc_zero(o_sub_c6_,   m_o_sub_c6_,   v_o_sub_c6_,   t_o_sub_c6_,   static_cast<size_t>(kNumCoarse) * n_s1_sub_gz2_ * 6u);

        // Stage-2 Linear (s2)
        alloc_zero(s2_glob_,     m_s2_glob_,     v_s2_glob_,     t_s2_glob_,     n_s2_d4_);
        alloc_zero(s2_c6_,       m_s2_c6_,       v_s2_c6_,       t_s2_c6_,       static_cast<size_t>(kNumCoarse) * n_s2_d4_);
        alloc_zero(s2_fine_,     m_s2_fine_,     v_s2_fine_,     t_s2_fine_,     static_cast<size_t>(kNumStages) * n_s2_d4_);
        alloc_zero(s2_sub_glob_, m_s2_sub_glob_, v_s2_sub_glob_, t_s2_sub_glob_, n_s2_sub_d4_);
        alloc_zero(s2_sub_c6_,   m_s2_sub_c6_,   v_s2_sub_c6_,   t_s2_sub_c6_,   static_cast<size_t>(kNumCoarse) * n_s2_sub_d4_);

        // VMob + bias + faithful sigma
        const size_t vm_sz = static_cast<size_t>(kNumStages) * kVmobStride;
        const size_t gz_sz = static_cast<size_t>(kNumStages) * n_s1_gz2_;
        alloc_zero(vmob_mob_, m_vm_mob_, v_vm_mob_, t_vm_mob_, vm_sz);
        alloc_zero(vmob_pot_, m_vm_pot_, v_vm_pot_, t_vm_pot_, vm_sz);
        alloc_zero(bias_,     m_bias_,   v_bias_,   t_bias_,   kNumStages);
        var_fp_.assign(gz_sz, 0.04f);
        m_var_.assign(gz_sz, 0.0f);
        v_var_.assign(gz_sz, 0.0f);
        t_var_.assign(gz_sz, static_cast<uint16_t>(0));

        stage_scale_.fill(1.0);
        stage_bias_off_.fill(0.0);

        // Occurrence counts at all 5 levels
        cnt_w_glob_.assign(n_s1_d4_, 0u);
        cnt_w_c6_.assign(static_cast<size_t>(kNumCoarse) * n_s1_d4_, 0u);
        cnt_w_fine_.assign(static_cast<size_t>(kNumStages) * n_s1_d4_, 0u);
        cnt_w_sub_glob_.assign(n_s1_sub_d4_, 0u);
        cnt_w_sub_c6_.assign(static_cast<size_t>(kNumCoarse) * n_s1_sub_d4_, 0u);

        cnt_gz_glob_.assign(n_s1_gz2_, 0u);
        cnt_gz_c6_.assign(static_cast<size_t>(kNumCoarse) * n_s1_gz2_, 0u);
        cnt_gz_fine_.assign(gz_sz, 0u);
        cnt_gz_sub_glob_.assign(n_s1_sub_gz2_, 0u);
        cnt_gz_sub_c6_.assign(static_cast<size_t>(kNumCoarse) * n_s1_sub_gz2_, 0u);

        cnt_s2_glob_.assign(n_s2_d4_, 0u);
        cnt_s2_c6_.assign(static_cast<size_t>(kNumCoarse) * n_s2_d4_, 0u);
        cnt_s2_fine_.assign(static_cast<size_t>(kNumStages) * n_s2_d4_, 0u);
        cnt_s2_sub_glob_.assign(n_s2_sub_d4_, 0u);
        cnt_s2_sub_c6_.assign(static_cast<size_t>(kNumCoarse) * n_s2_sub_d4_, 0u);
    }

    void set_uniform_counts(uint32_t c) {
        std::fill(cnt_w_glob_.begin(),      cnt_w_glob_.end(),      c);
        std::fill(cnt_w_c6_.begin(),        cnt_w_c6_.end(),        c);
        std::fill(cnt_w_fine_.begin(),      cnt_w_fine_.end(),      c);
        std::fill(cnt_w_sub_glob_.begin(),  cnt_w_sub_glob_.end(),  c);
        std::fill(cnt_w_sub_c6_.begin(),    cnt_w_sub_c6_.end(),    c);
        std::fill(cnt_gz_glob_.begin(),     cnt_gz_glob_.end(),     c);
        std::fill(cnt_gz_c6_.begin(),       cnt_gz_c6_.end(),       c);
        std::fill(cnt_gz_fine_.begin(),     cnt_gz_fine_.end(),     c);
        std::fill(cnt_gz_sub_glob_.begin(), cnt_gz_sub_glob_.end(), c);
        std::fill(cnt_gz_sub_c6_.begin(),   cnt_gz_sub_c6_.end(),   c);
        std::fill(cnt_s2_glob_.begin(),     cnt_s2_glob_.end(),     c);
        std::fill(cnt_s2_c6_.begin(),       cnt_s2_c6_.end(),       c);
        std::fill(cnt_s2_fine_.begin(),     cnt_s2_fine_.end(),     c);
        std::fill(cnt_s2_sub_glob_.begin(), cnt_s2_sub_glob_.end(), c);
        std::fill(cnt_s2_sub_c6_.begin(),   cnt_s2_sub_c6_.end(),   c);
    }

    void set_cnt_s1_gz2(int st, uint32_t gz2_id, uint32_t c) noexcept {
        cnt_gz_fine_[static_cast<size_t>(st) * n_s1_gz2_ + gz2_id] = c;
    }

    void init_fm_factors(uint64_t seed, int min_fm_count = 0, double stddev = 0.02,
                         bool init_fine = true) {
        uint64_t st = seed ^ 0xF1F2F3F400000001ULL;
        auto next_u01 = [&]() noexcept -> double {
            uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z ^= (z >> 31);
            return (static_cast<double>(z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        };
        auto fill_pair = [&](std::vector<float>& ep, std::vector<float>& op,
                             std::vector<float>& me, std::vector<float>& ve, std::vector<uint16_t>& te,
                             std::vector<float>& mo, std::vector<float>& vo, std::vector<uint16_t>& to,
                             const std::vector<uint32_t>& cnts, double sd_scale) {
            std::fill(ep.begin(), ep.end(), 0.0f);
            std::fill(op.begin(), op.end(), 0.0f);
            std::fill(me.begin(), me.end(), 0.0f);
            std::fill(ve.begin(), ve.end(), 0.0f);
            std::fill(te.begin(), te.end(), static_cast<uint16_t>(0));
            std::fill(mo.begin(), mo.end(), 0.0f);
            std::fill(vo.begin(), vo.end(), 0.0f);
            std::fill(to.begin(), to.end(), static_cast<uint16_t>(0));
            if (sd_scale <= 0.0) return;
            const double sd = stddev * sd_scale;
            for (size_t idx = 0; idx < cnts.size(); ++idx) {
                if (cnts[idx] < static_cast<uint32_t>(std::max(0, min_fm_count))) continue;
                for (int d = 0; d < 6; ++d) {
                    const double u1 = std::max(1e-12, next_u01());
                    const double u2 = next_u01();
                    const double r  = sd * std::sqrt(-2.0 * std::log(u1));
                    const double th = 6.283185307179586 * u2;
                    ep[idx * 6u + static_cast<size_t>(d)] = static_cast<float>(r * std::cos(th));
                    op[idx * 6u + static_cast<size_t>(d)] = static_cast<float>(r * std::sin(th));
                }
            }
        };
        fill_pair(e_sub_glob_, o_sub_glob_, m_e_sub_glob_, v_e_sub_glob_, t_e_sub_glob_, m_o_sub_glob_, v_o_sub_glob_, t_o_sub_glob_, cnt_gz_sub_glob_, 0.65);
        fill_pair(e_sub_c6_,   o_sub_c6_,   m_e_sub_c6_,   v_e_sub_c6_,   t_e_sub_c6_,   m_o_sub_c6_,   v_o_sub_c6_,   t_o_sub_c6_,   cnt_gz_sub_c6_,   0.35);
        fill_pair(e_glob_,     o_glob_,     m_e_glob_,     v_e_glob_,     t_e_glob_,     m_o_glob_,     v_o_glob_,     t_o_glob_,     cnt_gz_glob_,     0.55);
        fill_pair(e_c6_,       o_c6_,       m_e_c6_,       v_e_c6_,       t_e_c6_,       m_o_c6_,       v_o_c6_,       t_o_c6_,       cnt_gz_c6_,       0.30);
        fill_pair(e_fine_,     o_fine_,     m_e_fine_,     v_e_fine_,     t_e_fine_,     m_o_fine_,     v_o_fine_,     t_o_fine_,     cnt_gz_fine_,     init_fine ? 0.15 : 0.0);
    }

    struct ForwardCache {
        int      st      = 0;
        int      c6      = 0;
        int      band    = 0;
        int      bucket  = 0;
        uint32_t s1_d4[kNumS1Inst]{};
        uint32_t s1_gz2[kNumS1Inst]{};
        int8_t   s1_sgn[kNumS1Inst]{};
        uint32_t s1_sub_d4[kNumS1Inst]{};
        uint32_t s1_sub_gz2[kNumS1Inst]{};
        int8_t   s1_sub_sgn[kNumS1Inst]{};
        float    pat_mask[kNumS1Inst]{};
        float    ch_mask[6]{};
        uint32_t s2_d4[kNumS2Inst]{};
        uint32_t s2_sub_d4[kNumS2Inst]{};
        uint32_t vm_mob_idx = 0;
        uint32_t vm_pot_idx = 0;
        double   e_eff[kNumS1Inst][6]{};
        double   o_eff[kNumS1Inst][6]{};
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
        constexpr double kW[11]   = {0.90, 1.05, 1.25, 1.45, 1.60, 1.70, 1.75, 1.75, 1.50, 1.25, 0.90};
        constexpr double kDel[11] = {8.0,  7.5,  7.0,  6.5,  6.0,  5.5,  5.0,  4.5,  4.0,  3.5,  3.0};
        constexpr double kTau[11] = {7.5,  7.0,  6.5,  6.0,  5.5,  4.8,  4.2,  3.8,  3.4,  3.0,  2.8};
        constexpr double kWdl[11] = {0.25, 0.25, 0.25, 0.25, 0.25, 0.20, 0.20, 0.20, 0.15, 0.10, 0.10};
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
            if (ply < 24)                    w_q = 0.80;
            else if (ply >= 30 && ply <= 40) w_q = 0.40;
            else                             w_q = 0.55;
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
        fc.c6     = coarse_of(fc.st);
        fc.band   = fc.st >> 1;
        fc.bucket = std::clamp(ply_c / 10, 0, 5);

        const auto& tbl = EvalT::tables();
        const auto& ct  = canon_tables();

        uint8_t trit[64];
        for (int sq = 0; sq < 64; ++sq) {
            const uint64_t bit = 1ULL << sq;
            trit[sq] = (O & bit) ? 2u : ((P & bit) ? 0u : 1u);
        }

        const size_t w_c6_base   = static_cast<size_t>(fc.c6) * n_s1_d4_;
        const size_t w_fine_base = static_cast<size_t>(fc.st) * n_s1_d4_;
        const size_t ws_c6_base  = static_cast<size_t>(fc.c6) * n_s1_sub_d4_;
        double lin_s1 = static_cast<double>(bias_[static_cast<size_t>(fc.st)]);

        for (int p = 0; p < kNumS1Inst; ++p) {
            const auto& ps = tbl.pats[static_cast<size_t>(p)];
            uint32_t raw_idx = 0;
            uint32_t mul = 1;
            for (int i = 0; i < ps.num_cells; ++i) {
                raw_idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                mul *= 3u;
            }
            const uint32_t goff   = ps.table_offset + raw_idx;
            const uint32_t d4c    = ct.s1_d4_canon[goff];
            const uint32_t gzc    = ct.s1_gz2_canon[goff];
            const uint32_t sd4c   = ct.s1_sub_d4_canon[goff];
            const uint32_t sgzc   = ct.s1_sub_gz2_canon[goff];
            fc.s1_d4[p]      = d4c;
            fc.s1_gz2[p]     = gzc;
            fc.s1_sgn[p]     = ct.s1_gz2_sign[goff];
            fc.s1_sub_d4[p]  = sd4c;
            fc.s1_sub_gz2[p] = sgzc;
            fc.s1_sub_sgn[p] = ct.s1_sub_gz2_sign[goff];

            double w_val = static_cast<double>(w_glob_[d4c])
                         + static_cast<double>(w_c6_[w_c6_base + d4c])
                         + static_cast<double>(w_fine_[w_fine_base + d4c]);
            if (sd4c != kInvalidSub) {
                w_val += static_cast<double>(w_sub_glob_[sd4c])
                       + static_cast<double>(w_sub_c6_[ws_c6_base + sd4c]);
            }
            lin_s1 += w_val;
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

            const size_t gz_c6_base   = static_cast<size_t>(fc.c6) * n_s1_gz2_;
            const size_t gz_fine_base = static_cast<size_t>(fc.st) * n_s1_gz2_;
            const size_t sg_c6_base   = static_cast<size_t>(fc.c6) * n_s1_sub_gz2_;

            double self_sum[6]{};
            for (int p = 0; p < kNumS1Inst; ++p) {
                const uint32_t gzc  = fc.s1_gz2[p];
                const uint32_t sgzc = fc.s1_sub_gz2[p];
                if (cfg.min_fm_count > 0 &&
                    cnt_gz_fine_[gz_fine_base + gzc] < static_cast<uint32_t>(cfg.min_fm_count)) {
                    fc.pat_mask[p] = 0.0f;
                    continue;
                }
                float mk = 1.0f;
                if (cfg.apply_dropout && pat_thresh > 0ULL) {
                    mk = ((next_drop_rng(rng) % 10000ULL) < pat_thresh) ? 0.0f : pat_keep_inv;
                }
                fc.pat_mask[p] = mk;
                if (mk == 0.0f) continue;

                const size_t eo_glob_off = static_cast<size_t>(gzc) * 6u;
                const size_t eo_c6_off   = (gz_c6_base + gzc) * 6u;
                const size_t eo_fine_off = (gz_fine_base + gzc) * 6u;
                const bool   has_sub     = (sgzc != kInvalidSub);
                const size_t sub_g_off   = has_sub ? (static_cast<size_t>(sgzc) * 6u) : 0u;
                const size_t sub_c_off   = has_sub ? ((sg_c6_base + sgzc) * 6u) : 0u;

                const double sgn_p = static_cast<double>(fc.s1_sgn[p]);
                const double sgn_q = static_cast<double>(fc.s1_sub_sgn[p]);
                const double mk_d  = static_cast<double>(mk);
                const double mk2   = mk_d * mk_d;

                for (int d = 0; d < 6; ++d) {
                    double ev = static_cast<double>(e_glob_[eo_glob_off + static_cast<size_t>(d)])
                              + static_cast<double>(e_c6_[eo_c6_off + static_cast<size_t>(d)]);
                    if (cfg.fm_fine_enabled) {
                        ev += static_cast<double>(e_fine_[eo_fine_off + static_cast<size_t>(d)]);
                    }
                    if (has_sub) {
                        ev += static_cast<double>(e_sub_glob_[sub_g_off + static_cast<size_t>(d)])
                            + static_cast<double>(e_sub_c6_[sub_c_off + static_cast<size_t>(d)]);
                    }

                    double ov = 0.0;
                    if (sgn_p != 0.0) {
                        double op_raw = static_cast<double>(o_glob_[eo_glob_off + static_cast<size_t>(d)])
                                      + static_cast<double>(o_c6_[eo_c6_off + static_cast<size_t>(d)]);
                        if (cfg.fm_fine_enabled) {
                            op_raw += static_cast<double>(o_fine_[eo_fine_off + static_cast<size_t>(d)]);
                        }
                        ov = sgn_p * op_raw;
                        if (has_sub && sgn_q != 0.0) {
                            const double oq_raw = static_cast<double>(o_sub_glob_[sub_g_off + static_cast<size_t>(d)])
                                                + static_cast<double>(o_sub_c6_[sub_c_off + static_cast<size_t>(d)]);
                            ov += sgn_q * oq_raw;
                        }
                    }

                    fc.e_eff[p][d] = ev;
                    fc.o_eff[p][d] = ov;
                    fc.E[d]       += mk_d * ev;
                    fc.O[d]       += mk_d * ov;
                    self_sum[d]   += mk2 * ev * ov;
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

        const size_t s2_c6_base   = static_cast<size_t>(fc.c6) * n_s2_d4_;
        const size_t s2_fine_base = static_cast<size_t>(fc.st) * n_s2_d4_;
        const size_t s2s_c6_base  = static_cast<size_t>(fc.c6) * n_s2_sub_d4_;
        double s2_sum = 0.0;
        for (int p = 0; p < kNumS2Inst; ++p) {
            const auto& ps = tbl.pats[static_cast<size_t>(kNumS1Inst + p)];
            uint32_t raw_idx = 0;
            uint32_t mul = 1;
            for (int i = 0; i < ps.num_cells; ++i) {
                raw_idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                mul *= 3u;
            }
            const uint32_t goff = ps.table_offset + raw_idx;
            const uint32_t d4c  = ct.s2_d4_canon[goff];
            const uint32_t sd4c = ct.s2_sub_d4_canon[goff];
            fc.s2_d4[p]     = d4c;
            fc.s2_sub_d4[p] = sd4c;

            s2_sum += static_cast<double>(s2_glob_[d4c])
                    + static_cast<double>(s2_c6_[s2_c6_base + d4c])
                    + static_cast<double>(s2_fine_[s2_fine_base + d4c]);
            if (sd4c != kInvalidSub) {
                s2_sum += static_cast<double>(s2_sub_glob_[sd4c])
                        + static_cast<double>(s2_sub_c6_[s2s_c6_base + sd4c]);
            }
        }
        fc.y_full = fc.y_g2 + s2_sum;
        return fc;
    }

    struct SparseKV {
        uint32_t key;
        float    val;
    };

    struct ThreadGrad {
        std::array<std::vector<SparseKV>, 4> g_w_glob, g_w_c6, g_w_fine, g_w_sub_glob, g_w_sub_c6;
        std::array<std::vector<SparseKV>, 4> g_e_glob, g_e_c6, g_e_fine, g_e_sub_glob, g_e_sub_c6;
        std::array<std::vector<SparseKV>, 4> g_o_glob, g_o_c6, g_o_fine, g_o_sub_glob, g_o_sub_c6;
        std::array<std::vector<SparseKV>, 4> g_s2_glob, g_s2_c6, g_s2_fine, g_s2_sub_glob, g_s2_sub_c6;
        std::array<std::vector<SparseKV>, 4> g_vm_mob;
        std::array<std::vector<SparseKV>, 4> g_vm_pot;
        std::array<double, kNumStages> g_bias{};
        BatchMetrics metrics{};

        struct CachedItem {
            ForwardCache fc;
            double       target   = 0.0;
            double       w_total  = 0.0;
            double       d_pred   = 0.0;
            double       d_s1     = 0.0;
            double       d_g2     = 0.0;
            double       g_slope  = 0.0;
            bool         is_slope = false;
        };
        std::vector<CachedItem> cache;

        void clear() {
            auto clr4 = [](std::array<std::vector<SparseKV>, 4>& a) {
                for (auto& v : a) v.clear();
            };
            clr4(g_w_glob); clr4(g_w_c6); clr4(g_w_fine); clr4(g_w_sub_glob); clr4(g_w_sub_c6);
            clr4(g_e_glob); clr4(g_e_c6); clr4(g_e_fine); clr4(g_e_sub_glob); clr4(g_e_sub_c6);
            clr4(g_o_glob); clr4(g_o_c6); clr4(g_o_fine); clr4(g_o_sub_glob); clr4(g_o_sub_c6);
            clr4(g_s2_glob); clr4(g_s2_c6); clr4(g_s2_fine); clr4(g_s2_sub_glob); clr4(g_s2_sub_c6);
            clr4(g_vm_mob);
            clr4(g_vm_pot);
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
            ensure_pool(active_threads);
            pool_.ptr->run(run_fwd);
        }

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
            ensure_pool(active_threads);
            pool_.ptr->run(run_bwd);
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
        std::vector<double> w_glob, w_c6, w_fine, w_sub_glob, w_sub_c6;
        std::vector<double> e_glob, e_c6, e_fine, e_sub_glob, e_sub_c6;
        std::vector<double> o_glob, o_c6, o_fine, o_sub_glob, o_sub_c6;
        std::vector<double> s2_glob, s2_c6, s2_fine, s2_sub_glob, s2_sub_c6;
        std::vector<double> vmob_mob, vmob_pot;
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
        auto accum = [](const std::array<std::vector<SparseKV>, 4>& src, size_t sz, std::vector<double>& dst) {
            dst.assign(sz, 0.0);
            for (int sh = 0; sh < 4; ++sh) {
                for (const auto& kv : src[static_cast<size_t>(sh)]) dst[kv.key] += static_cast<double>(kv.val);
            }
        };
        accum(tw.g_w_glob,     w_glob_.size(),     fg.w_glob);
        accum(tw.g_w_c6,       w_c6_.size(),       fg.w_c6);
        accum(tw.g_w_fine,     w_fine_.size(),     fg.w_fine);
        accum(tw.g_w_sub_glob, w_sub_glob_.size(), fg.w_sub_glob);
        accum(tw.g_w_sub_c6,   w_sub_c6_.size(),   fg.w_sub_c6);

        accum(tw.g_e_glob,     e_glob_.size(),     fg.e_glob);
        accum(tw.g_e_c6,       e_c6_.size(),       fg.e_c6);
        accum(tw.g_e_fine,     e_fine_.size(),     fg.e_fine);
        accum(tw.g_e_sub_glob, e_sub_glob_.size(), fg.e_sub_glob);
        accum(tw.g_e_sub_c6,   e_sub_c6_.size(),   fg.e_sub_c6);

        accum(tw.g_o_glob,     o_glob_.size(),     fg.o_glob);
        accum(tw.g_o_c6,       o_c6_.size(),       fg.o_c6);
        accum(tw.g_o_fine,     o_fine_.size(),     fg.o_fine);
        accum(tw.g_o_sub_glob, o_sub_glob_.size(), fg.o_sub_glob);
        accum(tw.g_o_sub_c6,   o_sub_c6_.size(),   fg.o_sub_c6);

        accum(tw.g_s2_glob,     s2_glob_.size(),     fg.s2_glob);
        accum(tw.g_s2_c6,       s2_c6_.size(),       fg.s2_c6);
        accum(tw.g_s2_fine,     s2_fine_.size(),     fg.s2_fine);
        accum(tw.g_s2_sub_glob, s2_sub_glob_.size(), fg.s2_sub_glob);
        accum(tw.g_s2_sub_c6,   s2_sub_c6_.size(),   fg.s2_sub_c6);

        accum(tw.g_vm_mob, vmob_mob_.size(), fg.vmob_mob);
        accum(tw.g_vm_pot, vmob_pot_.size(), fg.vmob_pot);
        fg.bias.assign(kNumStages, 0.0);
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
            const double pred = fc.y_full * stage_scale_[static_cast<size_t>(fc.st)]
                              + stage_bias_off_[static_cast<size_t>(fc.st)];
            double y = 0.0;
            (void)compute_sample_weight_and_target(s, y);
            const double err = pred - y;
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
                b.sv += pred;
                b.sy += y;
                b.vy.emplace_back(pred, y);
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
            const double p1 = f1.y_full * stage_scale_[static_cast<size_t>(f1.st)] + stage_bias_off_[static_cast<size_t>(f1.st)];
            const double p2 = f2.y_full * stage_scale_[static_cast<size_t>(f2.st)] + stage_bias_off_[static_cast<size_t>(f2.st)];
            const double sg1 = ((s1.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0 : 1.0;
            const double sg2 = ((s2.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0 : 1.0;
            const double dv  = sg1 * p1 - sg2 * p2;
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
            stage_scale_[static_cast<size_t>(st)]    = alpha;
            stage_bias_off_[static_cast<size_t>(st)] = beta;
        }
    }

    std::pair<double, double> train_faithful_sigma_oof(const MmapRingBufferV2& ring,
                                                       const std::vector<uint64_t>& val_indices,
                                                       const EoFmTrainConfig& cfg,
                                                       float init_var_val = 0.04f) {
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

        std::fill(var_fp_.begin(), var_fp_.end(), init_var_val);
        std::fill(m_var_.begin(), m_var_.end(), 0.0f);
        std::fill(v_var_.begin(), v_var_.end(), 0.0f);
        std::fill(t_var_.begin(), t_var_.end(), static_cast<uint16_t>(0));
        ensure_bc_cache(0.9f, 0.999f);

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
        std::vector<uint32_t> perm(samples.size());
        for (size_t i = 0; i < samples.size(); ++i) perm[i] = static_cast<uint32_t>(i);
        uint64_t rng = seed_ ^ 0x516A00001ULL;

        std::vector<SparseKV> grad_kv;
        grad_kv.reserve(bs * kNumS1Inst);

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
                    const double sig2  = std::max(0.04, s2_var);
                    const double raw_g = inv_n * 0.5 * (1.0 / sig2 - static_cast<double>(ss.r1_sq) / (sig2 * sig2));
                    const double g_sig2 = (s2_var > 0.04 || raw_g < 0.0) ? raw_g : 0.0;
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
                    if (t_var_[k] < 65535u) ++t_var_[k];
                    const uint16_t tc = t_var_[k];
                    float& mv = m_var_[k];
                    float& vv = v_var_[k];
                    mv = 0.9f * mv + 0.1f * gf;
                    vv = 0.999f * vv + 0.001f * gf * gf;
                    const float mhat = mv * inv_bc1_at(tc);
                    const float vhat = vv * inv_bc2_at(tc);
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

    struct BakedStageFP32 {
        std::vector<double> w_eff;   // [kS1States]
        std::vector<double> e_eff;   // [kS1States * 6]
        std::vector<double> o_eff;   // [kS1States * 6]
        std::vector<double> s2_eff;  // [kS2States]
        std::vector<double> vm_mob;  // [kVmobStride]
        std::vector<double> vm_pot;  // [kVmobStride]
        double              bias = 0.0;
    };

    static inline double eb_shrink(uint32_t n, double tau) noexcept {
        if (tau <= 0.0) return 1.0;
        const double nd = static_cast<double>(n);
        return nd / (nd + tau);
    }

    BakedStageFP32 bake_stage_fp32(int st, int min_fm_count = 0, bool use_eb_shrink = true,
                                   bool fm_fine_enabled = true) const {
        const auto& tbl = EvalT::tables();
        const auto& ct  = canon_tables();
        const int c6    = coarse_of(st);
        const double sc = stage_scale_[static_cast<size_t>(st)];
        const double s_sc = std::sqrt(std::max(0.01, sc));

        BakedStageFP32 out;
        out.w_eff.assign(kS1States, 0.0);
        out.e_eff.assign(static_cast<size_t>(kS1States) * 6u, 0.0);
        out.o_eff.assign(static_cast<size_t>(kS1States) * 6u, 0.0);
        out.s2_eff.assign(kS2States, 0.0);
        out.vm_mob.resize(kVmobStride);
        out.vm_pot.resize(kVmobStride);

        const size_t w_c6_base   = static_cast<size_t>(c6) * n_s1_d4_;
        const size_t w_fine_base = static_cast<size_t>(st) * n_s1_d4_;
        const size_t ws_c6_base  = static_cast<size_t>(c6) * n_s1_sub_d4_;
        const size_t gz_c6_base  = static_cast<size_t>(c6) * n_s1_gz2_;
        const size_t gz_fine_base = static_cast<size_t>(st) * n_s1_gz2_;
        const size_t sg_c6_base  = static_cast<size_t>(c6) * n_s1_sub_gz2_;

        for (int raw_s = 0; raw_s < kS1States; ++raw_s) {
            const uint32_t d4c  = ct.s1_d4_canon[static_cast<size_t>(raw_s)];
            const uint32_t gzc  = ct.s1_gz2_canon[static_cast<size_t>(raw_s)];
            const int8_t   sgn  = ct.s1_gz2_sign[static_cast<size_t>(raw_s)];
            const uint32_t sd4c = ct.s1_sub_d4_canon[static_cast<size_t>(raw_s)];
            const uint32_t sgzc = ct.s1_sub_gz2_canon[static_cast<size_t>(raw_s)];
            const int8_t   ssgn = ct.s1_sub_gz2_sign[static_cast<size_t>(raw_s)];

            const double ew_g = use_eb_shrink ? eb_shrink(cnt_w_glob_[d4c], 2.0) : 1.0;
            const double ew_c = use_eb_shrink ? eb_shrink(cnt_w_c6_[w_c6_base + d4c], 5.0) : 1.0;
            const double ew_f = use_eb_shrink ? eb_shrink(cnt_w_fine_[w_fine_base + d4c], 9.0) : 1.0;
            double w_val = static_cast<double>(w_glob_[d4c]) * ew_g
                         + static_cast<double>(w_c6_[w_c6_base + d4c]) * ew_c
                         + static_cast<double>(w_fine_[w_fine_base + d4c]) * ew_f;
            if (sd4c != kInvalidSub) {
                const double ew_sg = use_eb_shrink ? eb_shrink(cnt_w_sub_glob_[sd4c], 1.0) : 1.0;
                const double ew_sc = use_eb_shrink ? eb_shrink(cnt_w_sub_c6_[ws_c6_base + sd4c], 3.0) : 1.0;
                w_val += static_cast<double>(w_sub_glob_[sd4c]) * ew_sg
                       + static_cast<double>(w_sub_c6_[ws_c6_base + sd4c]) * ew_sc;
            }
            out.w_eff[static_cast<size_t>(raw_s)] = w_val * sc;

            if (min_fm_count > 0 && cnt_gz_fine_[gz_fine_base + gzc] < static_cast<uint32_t>(min_fm_count)) {
                continue;
            }
            const double ef_g = use_eb_shrink ? eb_shrink(cnt_gz_glob_[gzc], 4.0) : 1.0;
            const double ef_c = use_eb_shrink ? eb_shrink(cnt_gz_c6_[gz_c6_base + gzc], 10.0) : 1.0;
            const double ef_f = use_eb_shrink ? eb_shrink(cnt_gz_fine_[gz_fine_base + gzc], 18.0) : 1.0;
            const bool has_sub = (sgzc != kInvalidSub);
            const double ef_sg = (has_sub && use_eb_shrink) ? eb_shrink(cnt_gz_sub_glob_[sgzc], 2.0) : 1.0;
            const double ef_sc = (has_sub && use_eb_shrink) ? eb_shrink(cnt_gz_sub_c6_[sg_c6_base + sgzc], 6.0) : 1.0;

            const size_t dst_off = static_cast<size_t>(raw_s) * 6u;
            const size_t og_off  = static_cast<size_t>(gzc) * 6u;
            const size_t oc_off  = (gz_c6_base + gzc) * 6u;
            const size_t of_off  = (gz_fine_base + gzc) * 6u;
            const size_t osg_off = has_sub ? (static_cast<size_t>(sgzc) * 6u) : 0u;
            const size_t osc_off = has_sub ? ((sg_c6_base + sgzc) * 6u) : 0u;

            for (int d = 0; d < 6; ++d) {
                double ev = static_cast<double>(e_glob_[og_off + static_cast<size_t>(d)]) * ef_g
                          + static_cast<double>(e_c6_[oc_off + static_cast<size_t>(d)]) * ef_c;
                if (fm_fine_enabled) {
                    ev += static_cast<double>(e_fine_[of_off + static_cast<size_t>(d)]) * ef_f;
                }
                if (has_sub) {
                    ev += static_cast<double>(e_sub_glob_[osg_off + static_cast<size_t>(d)]) * ef_sg
                        + static_cast<double>(e_sub_c6_[osc_off + static_cast<size_t>(d)]) * ef_sc;
                }
                out.e_eff[dst_off + static_cast<size_t>(d)] = ev * s_sc;

                double ov = 0.0;
                if (sgn != 0) {
                    double op_raw = static_cast<double>(o_glob_[og_off + static_cast<size_t>(d)]) * ef_g
                                  + static_cast<double>(o_c6_[oc_off + static_cast<size_t>(d)]) * ef_c;
                    if (fm_fine_enabled) {
                        op_raw += static_cast<double>(o_fine_[of_off + static_cast<size_t>(d)]) * ef_f;
                    }
                    ov = static_cast<double>(sgn) * op_raw;
                    if (has_sub && ssgn != 0) {
                        const double oq_raw = static_cast<double>(o_sub_glob_[osg_off + static_cast<size_t>(d)]) * ef_sg
                                            + static_cast<double>(o_sub_c6_[osc_off + static_cast<size_t>(d)]) * ef_sc;
                        ov += static_cast<double>(ssgn) * oq_raw;
                    }
                }
                out.o_eff[dst_off + static_cast<size_t>(d)] = ov * s_sc;
            }
        }

        const size_t s2_c6_base   = static_cast<size_t>(c6) * n_s2_d4_;
        const size_t s2_fine_base = static_cast<size_t>(st) * n_s2_d4_;
        const size_t s2s_c6_base  = static_cast<size_t>(c6) * n_s2_sub_d4_;
        for (int raw_s = 0; raw_s < kS2States; ++raw_s) {
            const uint32_t d4c  = ct.s2_d4_canon[static_cast<size_t>(raw_s)];
            const uint32_t sd4c = ct.s2_sub_d4_canon[static_cast<size_t>(raw_s)];
            const double es_g = use_eb_shrink ? eb_shrink(cnt_s2_glob_[d4c], 2.0) : 1.0;
            const double es_c = use_eb_shrink ? eb_shrink(cnt_s2_c6_[s2_c6_base + d4c], 5.0) : 1.0;
            const double es_f = use_eb_shrink ? eb_shrink(cnt_s2_fine_[s2_fine_base + d4c], 9.0) : 1.0;
            double s2_val = static_cast<double>(s2_glob_[d4c]) * es_g
                          + static_cast<double>(s2_c6_[s2_c6_base + d4c]) * es_c
                          + static_cast<double>(s2_fine_[s2_fine_base + d4c]) * es_f;
            if (sd4c != kInvalidSub) {
                const double es_sg = use_eb_shrink ? eb_shrink(cnt_s2_sub_glob_[sd4c], 1.0) : 1.0;
                const double es_sc = use_eb_shrink ? eb_shrink(cnt_s2_sub_c6_[s2s_c6_base + sd4c], 3.0) : 1.0;
                s2_val += static_cast<double>(s2_sub_glob_[sd4c]) * es_sg
                        + static_cast<double>(s2_sub_c6_[s2s_c6_base + sd4c]) * es_sc;
            }
            out.s2_eff[static_cast<size_t>(raw_s)] = s2_val * sc;
        }

        const size_t vm_base = static_cast<size_t>(st) * kVmobStride;
        for (int i = 0; i < kVmobStride; ++i) {
            out.vm_mob[static_cast<size_t>(i)] = static_cast<double>(vmob_mob_[vm_base + static_cast<size_t>(i)]) * sc;
            out.vm_pot[static_cast<size_t>(i)] = static_cast<double>(vmob_pot_[vm_base + static_cast<size_t>(i)]) * sc;
        }
        out.bias = static_cast<double>(bias_[static_cast<size_t>(st)]) * sc
                 + stage_bias_off_[static_cast<size_t>(st)];
        (void)tbl;
        return out;
    }

    // Export quantized .p2z Weights (Hierarchical EB + Lossless Gauge Balance + Method B + Epistemic var)
    std::shared_ptr<EvalT::Weights> export_quantized_weights(int min_fm_count = 0,
                                                             bool use_eb_shrink = true,
                                                             bool log_stats = false) const {
        auto w = std::make_shared<EvalT::Weights>();
        const auto& ct = canon_tables();

        // Precompute hierarchical var parents (stage mean & coarse-6 mean)
        std::array<double, kNumStages> v_stage_mean{};
        for (int st = 0; st < kNumStages; ++st) {
            const size_t gb = static_cast<size_t>(st) * n_s1_gz2_;
            double wsum = 0.0, vsum = 0.0;
            for (uint32_t g = 0; g < n_s1_gz2_; ++g) {
                const uint32_t n = cnt_gz_fine_[gb + g];
                if (n == 0u) continue;
                wsum += static_cast<double>(n);
                vsum += static_cast<double>(n) * static_cast<double>(var_fp_[gb + g]);
            }
            v_stage_mean[static_cast<size_t>(st)] = (wsum > 0.0) ? (vsum / wsum) : 0.04;
        }

        std::vector<double> v_c6_parent(static_cast<size_t>(kNumCoarse) * n_s1_gz2_, 0.04);
        for (int c = 0; c < kNumCoarse; ++c) {
            const size_t cb = static_cast<size_t>(c) * n_s1_gz2_;
            for (uint32_t g = 0; g < n_s1_gz2_; ++g) {
                double wsum = 0.0, vsum = 0.0;
                double st_mean_acc = 0.0;
                int st_cnt = 0;
                for (int st = 0; st < kNumStages; ++st) {
                    if (coarse_of(st) != c) continue;
                    st_mean_acc += v_stage_mean[static_cast<size_t>(st)];
                    ++st_cnt;
                    const size_t gb = static_cast<size_t>(st) * n_s1_gz2_;
                    const uint32_t n = cnt_gz_fine_[gb + g];
                    if (n > 0u) {
                        wsum += static_cast<double>(n);
                        vsum += static_cast<double>(n) * static_cast<double>(var_fp_[gb + g]);
                    }
                }
                const double c6_fallback = (st_cnt > 0) ? (st_mean_acc / static_cast<double>(st_cnt)) : 0.04;
                v_c6_parent[cb + g] = (wsum > 0.0) ? (vsum / wsum) : c6_fallback;
            }
        }

        size_t total_s1_entries = 0;
        size_t cold_zero_entries = 0;
        size_t var_zero_entries = 0;

        for (int st = 0; st < kNumStages; ++st) {
            BakedStageFP32 baked = bake_stage_fp32(st, min_fm_count, use_eb_shrink, true);

            // Lossless per-stage, per-channel bilinear gauge balancing on baked (e_eff, o_eff)
            for (int d = 0; d < 6; ++d) {
                double max_e = 0.0;
                double max_o = 0.0;
                for (int raw_s = 0; raw_s < kS1States; ++raw_s) {
                    const size_t off = static_cast<size_t>(raw_s) * 6u + static_cast<size_t>(d);
                    max_e = std::max(max_e, std::abs(baked.e_eff[off]));
                    max_o = std::max(max_o, std::abs(baked.o_eff[off]));
                }
                if (max_e > 1e-4 && max_o > 1e-4) {
                    const double gamma = std::clamp(std::sqrt(max_o / max_e), 0.1, 10.0);
                    const double inv_g = 1.0 / gamma;
                    for (int raw_s = 0; raw_s < kS1States; ++raw_s) {
                        const size_t off = static_cast<size_t>(raw_s) * 6u + static_cast<size_t>(d);
                        baked.e_eff[off] *= gamma;
                        baked.o_eff[off] *= inv_g;
                    }
                }
            }

            double max_eo = 0.05;
            for (int raw_s = 0; raw_s < kS1States; ++raw_s) {
                const size_t off = static_cast<size_t>(raw_s) * 6u;
                for (int d = 0; d < 6; ++d) {
                    max_eo = std::max(max_eo, std::abs(baked.e_eff[off + static_cast<size_t>(d)]));
                    max_eo = std::max(max_eo, std::abs(baked.o_eff[off + static_cast<size_t>(d)]));
                }
            }

            auto& tab = w->stages[static_cast<size_t>(st)];
            const double ratio = max_eo / 127.0;
            const double raw_scale = std::ceil(8388608.0 * ratio * ratio);
            const int32_t fm_sc = static_cast<int32_t>(std::clamp(raw_scale, 32.0, 32767.0));
            tab.fm_scale = static_cast<int16_t>(fm_sc);
            const double S_eo = std::sqrt(8388608.0 / static_cast<double>(fm_sc));

            const size_t gz_base = static_cast<size_t>(st) * n_s1_gz2_;
            const size_t cb_base = static_cast<size_t>(coarse_of(st)) * n_s1_gz2_;

            for (int raw_s = 0; raw_s < kS1States; ++raw_s) {
                const uint32_t gzc = ct.s1_gz2_canon[static_cast<size_t>(raw_s)];
                const int8_t   sgn = ct.s1_gz2_sign[static_cast<size_t>(raw_s)];
                auto& dst = tab.s1[raw_s];
                const size_t off = static_cast<size_t>(raw_s) * 6u;

                int64_t dot_eo = 0;
                bool all_zero_eo = true;
                for (int d = 0; d < 6; ++d) {
                    const double ev = baked.e_eff[off + static_cast<size_t>(d)];
                    const double ov = baked.o_eff[off + static_cast<size_t>(d)];
                    dst.e[d] = eval::clamp_s8_sym(static_cast<int32_t>(std::lround(ev * S_eo)));
                    dst.o[d] = (sgn == 0) ? int8_t{0} : eval::clamp_s8_sym(static_cast<int32_t>(std::lround(ov * S_eo)));
                    dot_eo  += static_cast<int64_t>(dst.e[d]) * static_cast<int64_t>(dst.o[d]);
                    if (dst.e[d] != 0 || dst.o[d] != 0) all_zero_eo = false;
                }
                ++total_s1_entries;
                if (all_zero_eo) ++cold_zero_entries;

                // Method B: exact integer self-interaction absorption matching runtime sym_div_pow2_64<12>
                const int64_t self_q4 = eval::sym_div_pow2_64<12>(dot_eo * static_cast<int64_t>(fm_sc));
                const int64_t w_q4    = std::llround(baked.w_eff[static_cast<size_t>(raw_s)] * 2048.0);
                dst.w_tilde = eval::clamp_s16_sym(static_cast<int32_t>(w_q4 - self_q4));

                // Hierarchical Epistemic Bonus on var
                const double n_occ    = static_cast<double>(cnt_gz_fine_[gz_base + gzc]);
                const double v_hat    = static_cast<double>(var_fp_[gz_base + gzc]);
                const double v_parent = v_c6_parent[cb_base + gzc];
                const double v_interp = (n_occ * v_hat + 20.0 * v_parent) / (n_occ + 20.0);
                const double v_exp    = v_interp * (1.0 + 0.35 * (10.0 / (n_occ + 10.0)));
                const long v_q = std::lround(v_exp * 2048.0);
                dst.var = static_cast<uint16_t>(std::clamp<long>(v_q, 1L, 65535L));
                if (dst.var == 0u) ++var_zero_entries;
            }

            for (int raw_s = 0; raw_s < kS2States; ++raw_s) {
                tab.s2[raw_s] = eval::clamp_s16_sym(static_cast<int32_t>(std::lround(baked.s2_eff[static_cast<size_t>(raw_s)] * 2048.0)));
            }
            for (int a = 0; a < kVmobBins; ++a) {
                for (int b = 0; b < kVmobBins; ++b) {
                    const size_t idx = static_cast<size_t>(a * kVmobBins + b);
                    tab.vmob_mob[a][b] = eval::clamp_s16_sym(static_cast<int32_t>(std::lround(baked.vm_mob[idx] * 2048.0)));
                    tab.vmob_pot[a][b] = eval::clamp_s16_sym(static_cast<int32_t>(std::lround(baked.vm_pot[idx] * 2048.0)));
                }
            }
            tab.linear_bias = static_cast<int32_t>(std::lround(baked.bias * 2048.0));
        }

        if (log_stats) {
            const double cz_pct = 100.0 * static_cast<double>(cold_zero_entries) / static_cast<double>(std::max<size_t>(1, total_s1_entries));
            const double vz_pct = 100.0 * static_cast<double>(var_zero_entries) / static_cast<double>(std::max<size_t>(1, total_s1_entries));
            std::printf("[Export Baked Stats] Stage1_entries=%zu | cold_zero=%.2f%% | var==0=%.2f%%\n",
                        total_s1_entries, cz_pct, vz_pct);
            std::fflush(stdout);
        }

        w->symmetrize();
        return w;
    }

    std::pair<double, double> verify_quantization_gate(const std::vector<Sample32>& samples,
                                                       const EvalT::Weights& qw,
                                                       int min_fm_count = 0,
                                                       bool use_eb_shrink = true) const {
        auto wp = std::make_shared<EvalT::Weights>();
        wp->stages = qw.stages;
        EvalT ev(wp);

        std::array<BakedStageFP32, kNumStages> baked_stages;
        if (use_eb_shrink) {
            for (int st = 0; st < kNumStages; ++st) {
                baked_stages[static_cast<size_t>(st)] = bake_stage_fp32(st, min_fm_count, true, true);
            }
        }
        EoFmTrainConfig ref_cfg{};
        ref_cfg.fm_enabled      = true;
        ref_cfg.fm_fine_enabled = true;
        ref_cfg.apply_dropout   = false;
        ref_cfg.min_fm_count    = min_fm_count;

        double sum_sq = 0.0, max_err = 0.0;
        size_t n = 0;
        for (const auto& s : samples) {
            if (s.weight_q8 == 0u) continue;
            double fp = 0.0;
            if (use_eb_shrink) {
                fp = eval_baked_fp32(baked_stages, s.P, s.O, static_cast<int>(s.ply));
            } else {
                const auto fc = forward_fp32(s.P, s.O, static_cast<int>(s.ply), ref_cfg, 0ULL);
                fp = fc.y_full * stage_scale_[static_cast<size_t>(fc.st)]
                   + stage_bias_off_[static_cast<size_t>(fc.st)];
            }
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

    EoFmPipelineReport train_from_ring_v2(const MmapRingBufferV2& ring,
                                          const std::string& out_p2z_path,
                                          const EoFmTrainConfig& cfg) {
        const auto t_start = std::chrono::steady_clock::now();
        EoFmPipelineReport rep{};
        const uint64_t total_sz = ring.size();
        if (total_sz < 1000ULL) return rep;

        // 1. Deterministic 97% Train / 3% Val pair-aligned split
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

        for (uint64_t i = 0; i < total_sz; ++i) {
            const Sample32& s = ring.at(i);
            if (s.weight_q8 == 0u) continue;
            uint64_t split_P = s.P;
            uint64_t split_O = s.O;
            if ((i & 1ULL) == 1ULL && i > 0ULL && (s.flags & S32_PAIR_SECOND) != 0u && s.pair_salt != 0u) {
                const Sample32& sp = ring.at(i - 1ULL);
                if ((sp.flags & S32_PAIR_FIRST) != 0u && sp.pair_salt == s.pair_salt && sp.weight_q8 > 0u) {
                    const double dy = std::abs(q8_to_discs(sp.root_q_q8) - q8_to_discs(s.root_q_q8));
                    if (dy >= 0.5 && dy <= 8.0) {
                        split_P = sp.P;
                        split_O = sp.O;
                    }
                }
            }
            const bool is_val = (hash_board_d4_canonical(split_P, split_O) % 100ULL) < 3ULL;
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
        std::printf("[EoFmTrainer E8-A] Split: Train=%llu (pairs=%llu), Val=%llu (pairs=%llu)",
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

        // 2. 1-pass 4T parallel scan to count exact train occurrences across all 5 hierarchy levels
        {
            const auto& tbl = EvalT::tables();
            const auto& ct  = canon_tables();
            const int nth = std::max(1, cfg.num_threads);
            struct LocalCnt {
                std::vector<uint32_t> wg, wc, wf, wsg, wsc;
                std::vector<uint32_t> gg, gc, gf, gsg, gsc;
                std::vector<uint32_t> sg, sc, sf, ssg, ssc;
            };
            std::vector<LocalCnt> tcnt(static_cast<size_t>(nth));
            for (auto& lc : tcnt) {
                lc.wg.assign(cnt_w_glob_.size(), 0u);     lc.wc.assign(cnt_w_c6_.size(), 0u);
                lc.wf.assign(cnt_w_fine_.size(), 0u);     lc.wsg.assign(cnt_w_sub_glob_.size(), 0u);
                lc.wsc.assign(cnt_w_sub_c6_.size(), 0u);
                lc.gg.assign(cnt_gz_glob_.size(), 0u);    lc.gc.assign(cnt_gz_c6_.size(), 0u);
                lc.gf.assign(cnt_gz_fine_.size(), 0u);    lc.gsg.assign(cnt_gz_sub_glob_.size(), 0u);
                lc.gsc.assign(cnt_gz_sub_c6_.size(), 0u);
                lc.sg.assign(cnt_s2_glob_.size(), 0u);    lc.sc.assign(cnt_s2_c6_.size(), 0u);
                lc.sf.assign(cnt_s2_fine_.size(), 0u);    lc.ssg.assign(cnt_s2_sub_glob_.size(), 0u);
                lc.ssc.assign(cnt_s2_sub_c6_.size(), 0u);
            }

            auto scan_worker = [&](int tid) {
                const size_t beg = (train_indices.size() * static_cast<size_t>(tid)) / static_cast<size_t>(nth);
                const size_t end = (train_indices.size() * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nth);
                auto& lc = tcnt[static_cast<size_t>(tid)];
                uint8_t trit[64];
                for (size_t k = beg; k < end; ++k) {
                    const Sample32& s = ring.at(train_indices[k]);
                    const int st = EvalT::stage_for_ply(static_cast<int>(s.ply));
                    const int c6 = coarse_of(st);
                    const size_t wc_b  = static_cast<size_t>(c6) * n_s1_d4_;
                    const size_t wf_b  = static_cast<size_t>(st) * n_s1_d4_;
                    const size_t wsc_b = static_cast<size_t>(c6) * n_s1_sub_d4_;
                    const size_t gc_b  = static_cast<size_t>(c6) * n_s1_gz2_;
                    const size_t gf_b  = static_cast<size_t>(st) * n_s1_gz2_;
                    const size_t gsc_b = static_cast<size_t>(c6) * n_s1_sub_gz2_;
                    const size_t sc_b  = static_cast<size_t>(c6) * n_s2_d4_;
                    const size_t sf_b  = static_cast<size_t>(st) * n_s2_d4_;
                    const size_t ssc_b = static_cast<size_t>(c6) * n_s2_sub_d4_;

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
                        const uint32_t d4c  = ct.s1_d4_canon[goff];
                        const uint32_t gzc  = ct.s1_gz2_canon[goff];
                        ++lc.wg[d4c]; ++lc.wc[wc_b + d4c]; ++lc.wf[wf_b + d4c];
                        ++lc.gg[gzc]; ++lc.gc[gc_b + gzc]; ++lc.gf[gf_b + gzc];
                        const uint32_t sd4c = ct.s1_sub_d4_canon[goff];
                        if (sd4c != kInvalidSub) {
                            ++lc.wsg[sd4c]; ++lc.wsc[wsc_b + sd4c];
                        }
                        const uint32_t sgzc = ct.s1_sub_gz2_canon[goff];
                        if (sgzc != kInvalidSub) {
                            ++lc.gsg[sgzc]; ++lc.gsc[gsc_b + sgzc];
                        }
                    }
                    for (int p = 0; p < kNumS2Inst; ++p) {
                        const auto& ps = tbl.pats[static_cast<size_t>(kNumS1Inst + p)];
                        uint32_t raw_idx = 0, mul = 1;
                        for (int i = 0; i < ps.num_cells; ++i) {
                            raw_idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                            mul *= 3u;
                        }
                        const uint32_t goff = ps.table_offset + raw_idx;
                        const uint32_t d4c  = ct.s2_d4_canon[goff];
                        ++lc.sg[d4c]; ++lc.sc[sc_b + d4c]; ++lc.sf[sf_b + d4c];
                        const uint32_t sd4c = ct.s2_sub_d4_canon[goff];
                        if (sd4c != kInvalidSub) {
                            ++lc.ssg[sd4c]; ++lc.ssc[ssc_b + sd4c];
                        }
                    }
                }
            };
            if (nth <= 1) {
                scan_worker(0);
            } else {
                ensure_pool(nth);
                pool_.ptr->run(scan_worker);
            }

            auto reduce_cnt = [&](std::vector<uint32_t>& dst, auto member) {
                for (int t = 0; t < nth; ++t) {
                    const auto& src = tcnt[static_cast<size_t>(t)].*member;
                    for (size_t i = 0; i < dst.size(); ++i) dst[i] += src[i];
                }
            };
            reduce_cnt(cnt_w_glob_, &LocalCnt::wg); reduce_cnt(cnt_w_c6_, &LocalCnt::wc);
            reduce_cnt(cnt_w_fine_, &LocalCnt::wf); reduce_cnt(cnt_w_sub_glob_, &LocalCnt::wsg);
            reduce_cnt(cnt_w_sub_c6_, &LocalCnt::wsc);
            reduce_cnt(cnt_gz_glob_, &LocalCnt::gg); reduce_cnt(cnt_gz_c6_, &LocalCnt::gc);
            reduce_cnt(cnt_gz_fine_, &LocalCnt::gf); reduce_cnt(cnt_gz_sub_glob_, &LocalCnt::gsg);
            reduce_cnt(cnt_gz_sub_c6_, &LocalCnt::gsc);
            reduce_cnt(cnt_s2_glob_, &LocalCnt::sg); reduce_cnt(cnt_s2_c6_, &LocalCnt::sc);
            reduce_cnt(cnt_s2_fine_, &LocalCnt::sf); reduce_cnt(cnt_s2_sub_glob_, &LocalCnt::ssg);
            reduce_cnt(cnt_s2_sub_c6_, &LocalCnt::ssc);

            size_t unseen_glob = 0;
            for (uint32_t c : cnt_gz_glob_) if (c == 0u) ++unseen_glob;
            std::printf("[EoFmTrainer E8-A] Hierarchical Count Scan: GZ2_glob=%zu (unseen=%.2f%%), GZ2_sub_glob=%u\n",
                        cnt_gz_glob_.size(),
                        100.0 * static_cast<double>(unseen_glob) / static_cast<double>(std::max<size_t>(1, cnt_gz_glob_.size())),
                        n_s1_sub_gz2_);
            std::fflush(stdout);
        }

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

        struct DenseSnapshot {
            std::vector<float> w_glob, w_c6, w_sub_glob, w_sub_c6;
            std::vector<float> e_glob, e_c6, e_sub_glob, e_sub_c6;
            std::vector<float> o_glob, o_c6, o_sub_glob, o_sub_c6;
            std::vector<float> s2_glob, s2_c6, s2_sub_glob, s2_sub_c6;
            std::vector<float> vm_mob, vm_pot, bias;
        };
        struct FineSnapshot {
            std::vector<float> w_fine, e_fine, o_fine, s2_fine;
        };
        struct FullSnapshot {
            DenseSnapshot dense;
            FineSnapshot  fine;
        };

        auto snap_dense = [&](DenseSnapshot& d) {
            d.w_glob = w_glob_; d.w_c6 = w_c6_; d.w_sub_glob = w_sub_glob_; d.w_sub_c6 = w_sub_c6_;
            d.e_glob = e_glob_; d.e_c6 = e_c6_; d.e_sub_glob = e_sub_glob_; d.e_sub_c6 = e_sub_c6_;
            d.o_glob = o_glob_; d.o_c6 = o_c6_; d.o_sub_glob = o_sub_glob_; d.o_sub_c6 = o_sub_c6_;
            d.s2_glob = s2_glob_; d.s2_c6 = s2_c6_; d.s2_sub_glob = s2_sub_glob_; d.s2_sub_c6 = s2_sub_c6_;
            d.vm_mob = vmob_mob_; d.vm_pot = vmob_pot_; d.bias = bias_;
        };
        auto restore_dense = [&](const DenseSnapshot& d) {
            w_glob_ = d.w_glob; w_c6_ = d.w_c6; w_sub_glob_ = d.w_sub_glob; w_sub_c6_ = d.w_sub_c6;
            e_glob_ = d.e_glob; e_c6_ = d.e_c6; e_sub_glob_ = d.e_sub_glob; e_sub_c6_ = d.e_sub_c6;
            o_glob_ = d.o_glob; o_c6_ = d.o_c6; o_sub_glob_ = d.o_sub_glob; o_sub_c6_ = d.o_sub_c6;
            s2_glob_ = d.s2_glob; s2_c6_ = d.s2_c6; s2_sub_glob_ = d.s2_sub_glob; s2_sub_c6_ = d.s2_sub_c6;
            vmob_mob_ = d.vm_mob; vmob_pot_ = d.vm_pot; bias_ = d.bias;
        };
        auto snap_fine = [&](FineSnapshot& f) {
            f.w_fine = w_fine_; f.e_fine = e_fine_; f.o_fine = o_fine_; f.s2_fine = s2_fine_;
        };
        auto restore_fine = [&](const FineSnapshot& f) {
            w_fine_ = f.w_fine; e_fine_ = f.e_fine; o_fine_ = f.o_fine; s2_fine_ = f.s2_fine;
        };

        DenseSnapshot ema_dense{};
        bool ema_init = false;
        auto update_ema = [&]() {
            if (!ema_init) {
                snap_dense(ema_dense);
                ema_init = true;
                return;
            }
            const float beta = std::pow(0.9995f, 250.0f);
            const float omb  = 1.0f - beta;
            auto blend = [&](std::vector<float>& dst, const std::vector<float>& src) {
                for (size_t i = 0; i < dst.size(); ++i) dst[i] = beta * dst[i] + omb * src[i];
            };
            blend(ema_dense.w_glob, w_glob_); blend(ema_dense.w_c6, w_c6_);
            blend(ema_dense.w_sub_glob, w_sub_glob_); blend(ema_dense.w_sub_c6, w_sub_c6_);
            blend(ema_dense.e_glob, e_glob_); blend(ema_dense.e_c6, e_c6_);
            blend(ema_dense.e_sub_glob, e_sub_glob_); blend(ema_dense.e_sub_c6, e_sub_c6_);
            blend(ema_dense.o_glob, o_glob_); blend(ema_dense.o_c6, o_c6_);
            blend(ema_dense.o_sub_glob, o_sub_glob_); blend(ema_dense.o_sub_c6, o_sub_c6_);
            blend(ema_dense.s2_glob, s2_glob_); blend(ema_dense.s2_c6, s2_c6_);
            blend(ema_dense.s2_sub_glob, s2_sub_glob_); blend(ema_dense.s2_sub_c6, s2_sub_c6_);
            blend(ema_dense.vm_mob, vmob_mob_); blend(ema_dense.vm_pot, vmob_pot_);
            blend(ema_dense.bias, bias_);
        };

        struct ShuffleDeck {
            std::vector<uint64_t> order;
            size_t                cursor = 0u;
        };
        auto shuffle_deck = [&](ShuffleDeck& dk) {
            const size_t n = dk.order.size();
            for (size_t i = n; i > 1u; --i) {
                const size_t j = static_cast<size_t>(next_u64() % static_cast<uint64_t>(i));
                std::swap(dk.order[i - 1u], dk.order[j]);
            }
            dk.cursor = 0u;
        };
        auto init_deck = [&](ShuffleDeck& dk, const std::vector<uint64_t>& src) {
            dk.order = src;
            shuffle_deck(dk);
        };
        auto deck_next = [&](ShuffleDeck& dk) -> uint64_t {
            if (dk.cursor >= dk.order.size()) {
                shuffle_deck(dk);
            }
            return dk.order[dk.cursor++];
        };
        ShuffleDeck deck_all, deck_rec, deck_pall, deck_prec;
        init_deck(deck_all,  train_indices);
        init_deck(deck_rec,  recent_train_indices);
        init_deck(deck_pall, train_pair_indices);
        init_deck(deck_prec, recent_train_pair_indices);

        auto run_epoch_steps = [&](size_t num_steps, size_t step_offset, size_t total_phase_steps,
                                   const EoFmTrainConfig& base_cfg, float lr0, float lr1,
                                   const char* tag, bool track_ema) {
            for (size_t stp = 0; stp < num_steps; ++stp) {
                const double progress = static_cast<double>(step_offset + stp) / static_cast<double>(std::max<size_t>(1, total_phase_steps - 1));
                const float lr_cur = lr1 + 0.5f * (lr0 - lr1) * (1.0f + static_cast<float>(std::cos(3.14159265358979 * progress)));
                EoFmTrainConfig scfg = base_cfg;
                scfg.lr = lr_cur;

                batch_buf.clear();
                batch_buf.reserve(bs);
                for (size_t k = 0; k < bs; ++k) {
                    const bool pick_recent = (recent_thresh > 0ULL && !deck_rec.order.empty() &&
                                              (next_u64() % 10000ULL) < recent_thresh);
                    const uint64_t ridx = deck_next(pick_recent ? deck_rec : deck_all);
                    batch_buf.push_back(ring.at(ridx));
                }
                pair_buf.clear();
                if (ps_bs > 0u && !deck_pall.order.empty()) {
                    pair_buf.reserve(ps_bs);
                    for (size_t k = 0; k < ps_bs; ++k) {
                        const bool pick_recent = (recent_thresh > 0ULL && !deck_prec.order.empty() &&
                                                  (next_u64() % 10000ULL) < recent_thresh);
                        const uint64_t pidx = deck_next(pick_recent ? deck_prec : deck_pall);
                        Sample32 s1 = ring.at(pidx);
                        Sample32 s2 = ring.at(pidx + 1ULL);
                        if (q8_to_discs(s1.root_q_q8) < q8_to_discs(s2.root_q_q8)) std::swap(s1, s2);
                        pair_buf.push_back(Sample32Pair{s1, s2});
                    }
                }
                const size_t gstep = step_offset + stp + 1ULL;
                const auto m = train_step(batch_buf, scfg, pair_buf.empty() ? nullptr : &pair_buf, gstep);
                if (track_ema && (gstep % 250ULL == 0ULL)) {
                    update_ema();
                }
                if ((stp + 1) % 500u == 0u || stp + 1 == num_steps) {
                    std::printf("[%s] step %zu/%zu lr=%.5f | Loss=%.3f RMSE=%.2f MAE=%.2f Slope=%.3f PairAcc=%.3f\n",
                                tag, stp + 1, num_steps, lr_cur, m.total_loss, m.rmse_discs,
                                m.mae_discs, m.batch_slope, m.pair_rank_acc);
                    std::fflush(stdout);
                }
            }
        };

        // 3. Phase 1: Linear all-hierarchy + VMob warm-start (FM frozen)
        const size_t steps_per_epoch = std::max<size_t>(1, train_indices.size() / bs);
        EoFmTrainConfig p1_cfg = cfg;
        p1_cfg.fm_enabled      = false;
        p1_cfg.fm_fine_enabled = false;
        p1_cfg.apply_dropout   = false;
        p1_cfg.lin_lr_mult     = 1.0f;

        if (cfg.phase1_epochs > 0) {
            const size_t p1_total = static_cast<size_t>(cfg.phase1_epochs) * steps_per_epoch;
            for (int ep = 0; ep < cfg.phase1_epochs; ++ep) {
                run_epoch_steps(steps_per_epoch, static_cast<size_t>(ep) * steps_per_epoch, p1_total,
                                p1_cfg, cfg.p1_lr_start, cfg.p1_lr_end, "Phase1", false);
                rep.phase1_val = evaluate_val_indices(ring, val_indices, val_pair_indices, p1_cfg);
                std::printf("[Phase1 Ep %d Val] MAE=%.3f mid20_30_MAE=%.3f ForkLeafRMSE=%.3f MeanSlopeErr=%.4f PairAcc=%.4f\n",
                            ep + 1, rep.phase1_val.overall_mae_discs, rep.phase1_val.mid20_30_mae,
                            rep.phase1_val.fork_leaf_rmse, rep.phase1_val.mean_slope_err, rep.phase1_val.pair_acc);
                std::fflush(stdout);
            }
        }

        // 4. Phase 2a & Phase 2b: 3-stage curriculum (preserving linear v_* moments!)
        const int p2_tot_ep = std::max(0, cfg.phase2_epochs);
        const int p2a_ep = (p2_tot_ep <= 1) ? 0 : std::clamp(cfg.phase2a_epochs, 0, std::max(0, p2_tot_ep - 1));
        const int p2b_ep = std::max(0, p2_tot_ep - p2a_ep);
        const bool use_fm = (p2_tot_ep > 0);

        if (use_fm) {
            init_fm_factors(seed_ ^ 0xE0F52222ULL, cfg.min_fm_count, 0.02, false);
            adam_step_fm_ = 0;

            // Preserve linear Adam 2nd moments (m *= 0.5, v *= 0.8) to prevent Phase 2a linear explosion
            auto soften_lin_moments = [](std::vector<float>& mv, std::vector<float>& vv) {
                for (float& x : mv) x *= 0.5f;
                for (float& x : vv) x *= 0.8f;
            };
            soften_lin_moments(m_w_glob_, v_w_glob_); soften_lin_moments(m_w_c6_, v_w_c6_);
            soften_lin_moments(m_w_fine_, v_w_fine_); soften_lin_moments(m_w_sub_glob_, v_w_sub_glob_);
            soften_lin_moments(m_w_sub_c6_, v_w_sub_c6_);
            soften_lin_moments(m_s2_glob_, v_s2_glob_); soften_lin_moments(m_s2_c6_, v_s2_c6_);
            soften_lin_moments(m_s2_fine_, v_s2_fine_); soften_lin_moments(m_s2_sub_glob_, v_s2_sub_glob_);
            soften_lin_moments(m_s2_sub_c6_, v_s2_sub_c6_);
            soften_lin_moments(m_vm_mob_, v_vm_mob_); soften_lin_moments(m_vm_pot_, v_vm_pot_);
            soften_lin_moments(m_bias_, v_bias_);
        }

        FullSnapshot best_snap{};
        double best_comp = 1e18;

        // Phase 2a: Unlock coarse/global/sub-tuple FM (fine FM stays 0)
        if (p2a_ep > 0) {
            EoFmTrainConfig p2a_cfg = cfg;
            p2a_cfg.fm_enabled      = true;
            p2a_cfg.fm_fine_enabled = false;
            p2a_cfg.apply_dropout   = true;
            p2a_cfg.lin_lr_mult     = cfg.p2_lin_lr_ratio;

            const size_t p2a_total = static_cast<size_t>(p2a_ep) * steps_per_epoch;
            for (int ep = 0; ep < p2a_ep; ++ep) {
                run_epoch_steps(steps_per_epoch, static_cast<size_t>(ep) * steps_per_epoch, p2a_total,
                                p2a_cfg, cfg.p2_lr_start, cfg.p2_lr_start * 0.5f, "Phase2a", false);
                const EoFmValReport vr = evaluate_val_indices(ring, val_indices, val_pair_indices, p2a_cfg);
                std::printf("[Phase2a Ep %d Val] MAE=%.3f mid20_30=%.3f ForkLeafRMSE=%.3f MeanSlopeErr=%.4f PairAcc=%.4f Comp=%.4f\n",
                            ep + 1, vr.overall_mae_discs, vr.mid20_30_mae, vr.fork_leaf_rmse,
                            vr.mean_slope_err, vr.pair_acc, vr.composite_score);
                std::fflush(stdout);
                if (vr.composite_score < best_comp) {
                    best_comp = vr.composite_score;
                    rep.phase2_best_val = vr;
                    snap_dense(best_snap.dense);
                    snap_fine(best_snap.fine);
                }
            }
        }

        // Phase 2b: Unlock fine 22-stage FM + Hybrid EMA/SWA
        EoFmTrainConfig p2b_cfg = cfg;
        p2b_cfg.fm_enabled      = use_fm;
        p2b_cfg.fm_fine_enabled = (p2b_ep > 0);
        p2b_cfg.apply_dropout   = true;
        p2b_cfg.lin_lr_mult     = cfg.p2_lin_lr_ratio;

        if (p2b_ep > 0) {
            // Strict zero initialization for fine FM residuals (symmetry already broken by Phase 2a bases)
            std::fill(e_fine_.begin(), e_fine_.end(), 0.0f);
            std::fill(o_fine_.begin(), o_fine_.end(), 0.0f);
            std::fill(m_e_fine_.begin(), m_e_fine_.end(), 0.0f);
            std::fill(v_e_fine_.begin(), v_e_fine_.end(), 0.0f);
            std::fill(t_e_fine_.begin(), t_e_fine_.end(), static_cast<uint16_t>(0));
            std::fill(m_o_fine_.begin(), m_o_fine_.end(), 0.0f);
            std::fill(v_o_fine_.begin(), v_o_fine_.end(), 0.0f);
            std::fill(t_o_fine_.begin(), t_o_fine_.end(), static_cast<uint16_t>(0));

            const size_t half_steps = std::max<size_t>(1, steps_per_epoch / 2u);
            const size_t p2b_total  = static_cast<size_t>(p2b_ep) * steps_per_epoch;
            const size_t swa_start  = (p2b_ep >= 2) ? static_cast<size_t>(p2b_ep - 2) * steps_per_epoch : 0u;
            FineSnapshot swa_fine{};
            int swa_count = 0;

            size_t done_steps = 0;
            int eval_idx = 0;
            const float p2b_lr0 = (p2a_ep > 0) ? (cfg.p2_lr_start * 0.70f) : cfg.p2_lr_start;
            while (done_steps < p2b_total) {
                const size_t chunk = std::min(half_steps, p2b_total - done_steps);
                run_epoch_steps(chunk, done_steps, p2b_total, p2b_cfg, p2b_lr0, cfg.p2_lr_end, "Phase2b", true);
                done_steps += chunk;
                ++eval_idx;

                if (done_steps >= swa_start) {
                    if (swa_count == 0) {
                        snap_fine(swa_fine);
                    } else {
                        auto accum_swa = [&](std::vector<float>& dst, const std::vector<float>& src) {
                            for (size_t i = 0; i < dst.size(); ++i) dst[i] += src[i];
                        };
                        accum_swa(swa_fine.w_fine, w_fine_);
                        accum_swa(swa_fine.e_fine, e_fine_);
                        accum_swa(swa_fine.o_fine, o_fine_);
                        accum_swa(swa_fine.s2_fine, s2_fine_);
                    }
                    ++swa_count;
                }

                const EoFmValReport vr = evaluate_val_indices(ring, val_indices, val_pair_indices, p2b_cfg);
                std::printf("[Phase2b Eval #%d (step %zu/%zu) Val] MAE=%.3f mid20_30=%.3f ForkLeafRMSE=%.3f MeanSlopeErr=%.4f PairAcc=%.4f Comp=%.4f\n",
                            eval_idx, done_steps, p2b_total,
                            vr.overall_mae_discs, vr.mid20_30_mae, vr.fork_leaf_rmse,
                            vr.mean_slope_err, vr.pair_acc, vr.composite_score);
                std::fflush(stdout);
                if (vr.composite_score < best_comp) {
                    best_comp = vr.composite_score;
                    rep.phase2_best_val = vr;
                    snap_dense(best_snap.dense);
                    snap_fine(best_snap.fine);
                }
            }

            // Evaluate Hybrid EMA (dense) + SWA (fine) vs best checkpoint
            if (ema_init && swa_count > 0) {
                const float inv_swa = 1.0f / static_cast<float>(swa_count);
                for (float& x : swa_fine.w_fine)  x *= inv_swa;
                for (float& x : swa_fine.e_fine)  x *= inv_swa;
                for (float& x : swa_fine.o_fine)  x *= inv_swa;
                for (float& x : swa_fine.s2_fine) x *= inv_swa;
                restore_dense(ema_dense);
                restore_fine(swa_fine);
                const EoFmValReport hyb_vr = evaluate_val_indices(ring, val_indices, val_pair_indices, p2b_cfg);
                std::printf("[Phase2b Hybrid EMA+SWA Val] MAE=%.3f mid20_30=%.3f ForkLeafRMSE=%.3f MeanSlopeErr=%.4f PairAcc=%.4f Comp=%.4f (vs Best %.4f)\n",
                            hyb_vr.overall_mae_discs, hyb_vr.mid20_30_mae, hyb_vr.fork_leaf_rmse,
                            hyb_vr.mean_slope_err, hyb_vr.pair_acc, hyb_vr.composite_score, best_comp);
                std::fflush(stdout);
                if (hyb_vr.composite_score <= best_comp) {
                    best_comp = hyb_vr.composite_score;
                    rep.phase2_best_val = hyb_vr;
                } else if (!best_snap.dense.w_glob.empty()) {
                    restore_dense(best_snap.dense);
                    restore_fine(best_snap.fine);
                }
            } else if (!best_snap.dense.w_glob.empty()) {
                restore_dense(best_snap.dense);
                restore_fine(best_snap.fine);
            }
        }

        // 5. Phase 3: Unit-slope IRLS recalibration + OOF Faithful sigma + .p2z export
        const auto prev_scale = stage_scale_;
        const auto prev_boff  = stage_bias_off_;
        recalibrate_unit_slopes(ring, val_indices, p2b_cfg);
        EoFmValReport post_cal_val = evaluate_val_indices(ring, val_indices, val_pair_indices, p2b_cfg);
        if (p2b_ep > 0 && rep.phase2_best_val.mean_slope_err < 0.03 &&
            (post_cal_val.composite_score > rep.phase2_best_val.composite_score ||
             post_cal_val.mid20_30_mae > rep.phase2_best_val.mid20_30_mae + 0.02)) {
            stage_scale_    = prev_scale;
            stage_bias_off_ = prev_boff;
            std::printf("[Phase3 Unit-Slope Recal] SKIPPED (kept Phase2 Best: Comp %.4f vs %.4f, mid20_30 %.3f vs %.3f)\n",
                        rep.phase2_best_val.composite_score, post_cal_val.composite_score,
                        rep.phase2_best_val.mid20_30_mae, post_cal_val.mid20_30_mae);
        } else {
            std::printf("[Phase3 Unit-Slope Recal Val] MAE=%.3f mid20_30=%.3f MaxSlopeErr=%.4f MeanSlopeErr=%.4f Slopes=[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f]\n",
                        post_cal_val.overall_mae_discs, post_cal_val.mid20_30_mae,
                        post_cal_val.max_slope_err, post_cal_val.mean_slope_err,
                        post_cal_val.bucket_slopes[0], post_cal_val.bucket_slopes[1], post_cal_val.bucket_slopes[2],
                        post_cal_val.bucket_slopes[3], post_cal_val.bucket_slopes[4], post_cal_val.bucket_slopes[5]);
        }

        const auto [nll0, nll1] = train_faithful_sigma_oof(ring, val_indices, p2b_cfg);
        std::printf("[Phase3 Frozen-Trunk OOF Sigma] Val Gaussian NLL: %.4f -> %.4f\n", nll0, nll1);
        std::fflush(stdout);

        auto qw = export_quantized_weights(cfg.min_fm_count, use_fm, true);
        std::vector<Sample32> qgate_samples;
        const size_t qstride = std::max<size_t>(1, val_indices.size() / 5000u);
        for (size_t k = 0; k < val_indices.size() && qgate_samples.size() < 5000u; k += qstride) {
            qgate_samples.push_back(ring.at(val_indices[k]));
        }
        const auto [q_rms, q_max] = verify_quantization_gate(qgate_samples, *qw, cfg.min_fm_count, use_fm);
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
    const std::vector<float>& w_glob() const noexcept { return w_glob_; }
    const std::vector<float>& w_c6() const noexcept { return w_c6_; }
    const std::vector<float>& w_fine() const noexcept { return w_fine_; }
    const std::vector<float>& w_sub_glob() const noexcept { return w_sub_glob_; }
    const std::vector<float>& w_sub_c6() const noexcept { return w_sub_c6_; }

    const std::vector<float>& e_glob() const noexcept { return e_glob_; }
    const std::vector<float>& e_c6() const noexcept { return e_c6_; }
    const std::vector<float>& e_fine() const noexcept { return e_fine_; }
    const std::vector<float>& e_sub_glob() const noexcept { return e_sub_glob_; }
    const std::vector<float>& e_sub_c6() const noexcept { return e_sub_c6_; }

    const std::vector<float>& o_glob() const noexcept { return o_glob_; }
    const std::vector<float>& o_c6() const noexcept { return o_c6_; }
    const std::vector<float>& o_fine() const noexcept { return o_fine_; }
    const std::vector<float>& o_sub_glob() const noexcept { return o_sub_glob_; }
    const std::vector<float>& o_sub_c6() const noexcept { return o_sub_c6_; }

    const std::vector<float>& s2_glob() const noexcept { return s2_glob_; }
    const std::vector<float>& s2_c6() const noexcept { return s2_c6_; }
    const std::vector<float>& s2_fine() const noexcept { return s2_fine_; }
    const std::vector<float>& s2_sub_glob() const noexcept { return s2_sub_glob_; }
    const std::vector<float>& s2_sub_c6() const noexcept { return s2_sub_c6_; }

    const std::vector<float>& vmob_mob() const noexcept { return vmob_mob_; }
    const std::vector<float>& vmob_pot() const noexcept { return vmob_pot_; }
    const std::vector<float>& bias() const noexcept { return bias_; }
    const std::vector<float>& var_fp() const noexcept { return var_fp_; }

    std::vector<float>& mut_w_glob() noexcept { return w_glob_; }
    std::vector<float>& mut_w_c6() noexcept { return w_c6_; }
    std::vector<float>& mut_w_fine() noexcept { return w_fine_; }
    std::vector<float>& mut_w_sub_glob() noexcept { return w_sub_glob_; }
    std::vector<float>& mut_w_sub_c6() noexcept { return w_sub_c6_; }

    std::vector<float>& mut_e_glob() noexcept { return e_glob_; }
    std::vector<float>& mut_e_c6() noexcept { return e_c6_; }
    std::vector<float>& mut_e_fine() noexcept { return e_fine_; }
    std::vector<float>& mut_e_sub_glob() noexcept { return e_sub_glob_; }
    std::vector<float>& mut_e_sub_c6() noexcept { return e_sub_c6_; }

    std::vector<float>& mut_o_glob() noexcept { return o_glob_; }
    std::vector<float>& mut_o_c6() noexcept { return o_c6_; }
    std::vector<float>& mut_o_fine() noexcept { return o_fine_; }
    std::vector<float>& mut_o_sub_glob() noexcept { return o_sub_glob_; }
    std::vector<float>& mut_o_sub_c6() noexcept { return o_sub_c6_; }

    std::vector<float>& mut_s2_glob() noexcept { return s2_glob_; }
    std::vector<float>& mut_s2_c6() noexcept { return s2_c6_; }
    std::vector<float>& mut_s2_fine() noexcept { return s2_fine_; }
    std::vector<float>& mut_s2_sub_glob() noexcept { return s2_sub_glob_; }
    std::vector<float>& mut_s2_sub_c6() noexcept { return s2_sub_c6_; }

    std::vector<float>& mut_vmob_mob() noexcept { return vmob_mob_; }
    std::vector<float>& mut_vmob_pot() noexcept { return vmob_pot_; }
    std::vector<float>& mut_bias() noexcept { return bias_; }
    std::array<double, kNumStages>& mut_stage_scale() noexcept { return stage_scale_; }
    std::array<double, kNumStages>& mut_stage_bias_off() noexcept { return stage_bias_off_; }

    uint32_t num_s1_d4() const noexcept { return n_s1_d4_; }
    uint32_t num_s1_gz2() const noexcept { return n_s1_gz2_; }
    uint32_t num_s2_d4() const noexcept { return n_s2_d4_; }
    uint32_t num_s1_sub_d4() const noexcept { return n_s1_sub_d4_; }
    uint32_t num_s1_sub_gz2() const noexcept { return n_s1_sub_gz2_; }
    uint32_t num_s2_sub_d4() const noexcept { return n_s2_sub_d4_; }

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

        ct.s1_sub_d4_canon.assign(kS1States, kInvalidSub);
        ct.s1_sub_gz2_canon.assign(kS1States, kInvalidSub);
        ct.s1_sub_gz2_sign.assign(kS1States, 0);
        ct.s2_sub_d4_canon.assign(kS2States, kInvalidSub);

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

        // Build Stage-1 spatial sub-tuples: Edge8 (shared by tid 0 & 1) and Corner8 (tid 2)
        auto build_sub_d4_gz2 = [&](int k, const std::vector<std::array<uint8_t, 10>>& perms,
                                    uint32_t& next_d4, uint32_t& next_gz2,
                                    std::vector<uint32_t>& out_d4, std::vector<uint32_t>& out_gz2,
                                    std::vector<int8_t>& out_sgn) {
            const uint32_t sc = pow3_arr[k];
            const uint32_t max_i = sc - 1u;
            out_d4.assign(sc, 0u);
            out_gz2.assign(sc, 0u);
            out_sgn.assign(sc, 0);
            std::vector<uint32_t> local_d4(sc, 0u);
            std::vector<uint32_t> local_gz2(sc, 0u);
            std::vector<uint8_t> digits(static_cast<size_t>(k), 0);

            auto min_sub = [&](uint32_t s) noexcept -> uint32_t {
                uint32_t tmp = s;
                for (int i = 0; i < k; ++i) {
                    digits[static_cast<size_t>(i)] = static_cast<uint8_t>(tmp % 3u);
                    tmp /= 3u;
                }
                uint32_t canon = s;
                for (size_t si = 1; si < perms.size(); ++si) {
                    uint32_t ps = 0;
                    for (int i = 0; i < k; ++i) {
                        ps += static_cast<uint32_t>(digits[perms[si][static_cast<size_t>(i)]]) * pow3_arr[i];
                    }
                    if (ps < canon) canon = ps;
                }
                return canon;
            };
            for (uint32_t s = 0; s < sc; ++s) {
                const uint32_t cp = min_sub(s);
                if (cp == s) local_d4[s] = next_d4++;
                out_d4[s] = local_d4[cp];

                const uint32_t cn = min_sub(max_i - s);
                const uint32_t c_min = (cp < cn) ? cp : cn;
                if (s == c_min) local_gz2[s] = next_gz2++;
                out_gz2[s] = local_gz2[c_min];
                out_sgn[s] = (cp == cn) ? int8_t{0} : ((cp < cn) ? int8_t{1} : int8_t{-1});
            }
        };

        uint32_t next_s1_sub_d4  = 0u;
        uint32_t next_s1_sub_gz2 = 0u;
        // Edge8 (8 cells: 0..7, reversal stabilizer)
        std::vector<uint32_t> e8_d4, e8_gz2;
        std::vector<int8_t>   e8_sgn;
        build_sub_d4_gz2(8, {{{0,1,2,3,4,5,6,7,0,0}}, {{7,6,5,4,3,2,1,0,0,0}}},
                         next_s1_sub_d4, next_s1_sub_gz2, e8_d4, e8_gz2, e8_sgn);
        for (int tid : {0, 1}) {
            const auto& ts = tbl.types[static_cast<size_t>(tid)];
            for (uint32_t s = 0; s < ts.state_count; ++s) {
                const uint32_t sub_s = s % 6561u;
                ct.s1_sub_d4_canon[ts.table_offset + s]  = e8_d4[sub_s];
                ct.s1_sub_gz2_canon[ts.table_offset + s] = e8_gz2[sub_s];
                ct.s1_sub_gz2_sign[ts.table_offset + s]  = e8_sgn[sub_s];
            }
        }
        // Corner8 (8 cells: Corner3x3 omitting c(2,2), diagonal stabilizer)
        std::vector<uint32_t> c8_d4, c8_gz2;
        std::vector<int8_t>   c8_sgn;
        build_sub_d4_gz2(8, {{{0,1,2,3,4,5,6,7,0,0}}, {{0,3,6,1,4,7,2,5,0,0}}},
                         next_s1_sub_d4, next_s1_sub_gz2, c8_d4, c8_gz2, c8_sgn);
        {
            const auto& ts = tbl.types[2];
            for (uint32_t s = 0; s < ts.state_count; ++s) {
                const uint32_t sub_s = s % 6561u;
                ct.s1_sub_d4_canon[ts.table_offset + s]  = c8_d4[sub_s];
                ct.s1_sub_gz2_canon[ts.table_offset + s] = c8_gz2[sub_s];
                ct.s1_sub_gz2_sign[ts.table_offset + s]  = c8_sgn[sub_s];
            }
        }

        // Build Stage-2 spatial sub-tuples:
        //   tid 7 (Corner2x5 -> Corner2x4, 8c trivial stab, keep digits {0,1,2,3,5,6,7,8})
        //   tid 8 (Corner3x3+Diag -> Corner3x3, 9c diag stab, keep digits {0..8})
        //   tid 9 (Corner10_tri -> Corner8_tri, 8c diag stab, keep digits {0,1,2,4,5,6,7,8})
        uint32_t next_s2_sub_d4 = 0u;
        {
            const auto& ts7 = tbl.types[7];
            for (uint32_t s = 0; s < ts7.state_count; ++s) {
                uint32_t d[10];
                uint32_t tmp = s;
                for (int i = 0; i < 10; ++i) { d[i] = tmp % 3u; tmp /= 3u; }
                const uint32_t sub_s = d[0] + d[1]*3u + d[2]*9u + d[3]*27u
                                     + d[5]*81u + d[6]*243u + d[7]*729u + d[8]*2187u;
                ct.s2_sub_d4_canon[ts7.table_offset + s] = next_s2_sub_d4 + sub_s;
            }
            next_s2_sub_d4 += 6561u;
        }
        // Re-do tid 8 and tid 9 cleanly with dummy gz2 counter
        next_s2_sub_d4 = 6561u;
        {
            uint32_t dummy_gz = 0u;
            std::vector<uint32_t> c9_d4, c9_gz2;
            std::vector<int8_t>   c9_sgn;
            build_sub_d4_gz2(9, {{{0,1,2,3,4,5,6,7,8,0}}, {{0,3,6,1,4,7,2,5,8,0}}},
                             next_s2_sub_d4, dummy_gz, c9_d4, c9_gz2, c9_sgn);
            const auto& ts8 = tbl.types[8];
            for (uint32_t s = 0; s < ts8.state_count; ++s) {
                ct.s2_sub_d4_canon[ts8.table_offset + s] = c9_d4[s % 19683u];
            }
        }
        {
            uint32_t dummy_gz = 0u;
            std::vector<uint32_t> ct8_d4, ct8_gz2;
            std::vector<int8_t>   ct8_sgn;
            build_sub_d4_gz2(8, {{{0,1,2,3,4,5,6,7,0,0}}, {{0,3,6,1,4,7,2,5,0,0}}},
                             next_s2_sub_d4, dummy_gz, ct8_d4, ct8_gz2, ct8_sgn);
            const auto& ts9 = tbl.types[9];
            for (uint32_t s = 0; s < ts9.state_count; ++s) {
                uint32_t d[10];
                uint32_t tmp = s;
                for (int i = 0; i < 10; ++i) { d[i] = tmp % 3u; tmp /= 3u; }
                const uint32_t sub_s = d[0] + d[1]*3u + d[2]*9u + d[4]*27u
                                     + d[5]*81u + d[6]*243u + d[7]*729u + d[8]*2187u;
                ct.s2_sub_d4_canon[ts9.table_offset + s] = ct8_d4[sub_s];
            }
        }

        ct.num_s1_d4      = next_s1_d4;
        ct.num_s1_gz2     = next_s1_gz2;
        ct.num_s2_d4      = next_s2_d4;
        ct.num_s1_sub_d4  = next_s1_sub_d4;
        ct.num_s1_sub_gz2 = next_s1_sub_gz2;
        ct.num_s2_sub_d4  = next_s2_sub_d4;
        return ct;
    }

    double eval_baked_fp32(const std::array<BakedStageFP32, kNumStages>& stages,
                           uint64_t P, uint64_t O, int ply) const noexcept {
        const int ply_c = std::clamp(ply, 0, kNumPlies - 1);
        const int st    = EvalT::stage_for_ply(ply_c);
        const auto& tbl = EvalT::tables();
        const auto& bk  = stages[static_cast<size_t>(st)];

        uint8_t trit[64];
        for (int sq = 0; sq < 64; ++sq) {
            const uint64_t bit = 1ULL << sq;
            trit[sq] = (O & bit) ? 2u : ((P & bit) ? 0u : 1u);
        }

        double total = bk.bias;
        double E[6]{}, O_acc[6]{}, self[6]{};

        for (int p = 0; p < kNumS1Inst; ++p) {
            const auto& ps = tbl.pats[static_cast<size_t>(p)];
            uint32_t raw_idx = 0, mul = 1;
            for (int i = 0; i < ps.num_cells; ++i) {
                raw_idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                mul *= 3u;
            }
            const uint32_t goff = ps.table_offset + raw_idx;
            total += bk.w_eff[goff];
            const size_t eo_off = static_cast<size_t>(goff) * 6u;
            for (int d = 0; d < 6; ++d) {
                const double ev = bk.e_eff[eo_off + static_cast<size_t>(d)];
                const double ov = bk.o_eff[eo_off + static_cast<size_t>(d)];
                E[d]     += ev;
                O_acc[d] += ov;
                self[d]  += ev * ov;
            }
        }
        for (int d = 0; d < 6; ++d) total += E[d] * O_acc[d] - self[d];

        constexpr uint64_t kCornerMask = 0x8100000000000081ULL;
        const uint64_t mP = bb::get_moves(P, O), mO = bb::get_moves(O, P), Ebb = ~(P | O);
        const uint64_t potP = eval::dilate8(O) & Ebb, potO = eval::dilate8(P) & Ebb;
        const int idx_mP = std::min(bb::popcount(mP), 31), idx_mO = std::min(bb::popcount(mO), 31);
        const int idx_pP = std::min(bb::popcount(potP) + bb::popcount(mP & kCornerMask) * 2, 31);
        const int idx_pO = std::min(bb::popcount(potO) + bb::popcount(mO & kCornerMask) * 2, 31);
        total += bk.vm_mob[static_cast<size_t>(idx_mP * kVmobBins + idx_mO)];
        total += bk.vm_pot[static_cast<size_t>(idx_pP * kVmobBins + idx_pO)];

        for (int p = 0; p < kNumS2Inst; ++p) {
            const auto& ps = tbl.pats[static_cast<size_t>(kNumS1Inst + p)];
            uint32_t raw_idx = 0, mul = 1;
            for (int i = 0; i < ps.num_cells; ++i) {
                raw_idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                mul *= 3u;
            }
            total += bk.s2_eff[ps.table_offset + raw_idx];
        }
        return total;
    }

    void backward_from_cache(const ForwardCache& fc, double g_full,
                             const EoFmTrainConfig& cfg, ThreadGrad& tw,
                             double g_g2 = 0.0, double g_s1 = 0.0) const noexcept {
        const double g_s2_in = g_full;
        const double g_vm_in = g_full + g_g2;
        const double g_s1_in = g_full + g_g2 + g_s1;
        if (g_s2_in == 0.0 && g_vm_in == 0.0 && g_s1_in == 0.0) return;

        const uint32_t w_c6_base   = static_cast<uint32_t>(fc.c6) * n_s1_d4_;
        const uint32_t w_fine_base = static_cast<uint32_t>(fc.st) * n_s1_d4_;
        const uint32_t ws_c6_base  = static_cast<uint32_t>(fc.c6) * n_s1_sub_d4_;
        const uint32_t gz_c6_base  = static_cast<uint32_t>(fc.c6) * n_s1_gz2_;
        const uint32_t gz_fine_base = static_cast<uint32_t>(fc.st) * n_s1_gz2_;
        const uint32_t sg_c6_base  = static_cast<uint32_t>(fc.c6) * n_s1_sub_gz2_;
        const uint32_t s2_c6_base  = static_cast<uint32_t>(fc.c6) * n_s2_d4_;
        const uint32_t s2_fine_base = static_cast<uint32_t>(fc.st) * n_s2_d4_;
        const uint32_t s2s_c6_base = static_cast<uint32_t>(fc.c6) * n_s2_sub_d4_;
        const uint32_t vm_base     = static_cast<uint32_t>(fc.st) * kVmobStride;

        if (g_vm_in != 0.0) {
            const float gf_vm = static_cast<float>(g_vm_in);
            tw.g_vm_mob[fc.vm_mob_idx & 3u].push_back(SparseKV{vm_base + fc.vm_mob_idx, gf_vm});
            tw.g_vm_pot[fc.vm_pot_idx & 3u].push_back(SparseKV{vm_base + fc.vm_pot_idx, gf_vm});
        }

        if (g_s2_in != 0.0) {
            const float gf_s2 = static_cast<float>(g_s2_in);
            for (int p = 0; p < kNumS2Inst; ++p) {
                const uint32_t d4c  = fc.s2_d4[p];
                const uint32_t sd4c = fc.s2_sub_d4[p];
                const uint32_t sh_d4 = d4c & 3u;
                tw.g_s2_glob[sh_d4].push_back(SparseKV{d4c, gf_s2});
                tw.g_s2_c6[sh_d4].push_back(SparseKV{s2_c6_base + d4c, gf_s2});
                tw.g_s2_fine[sh_d4].push_back(SparseKV{s2_fine_base + d4c, gf_s2});
                if (sd4c != kInvalidSub) {
                    const uint32_t sh_sd4 = sd4c & 3u;
                    tw.g_s2_sub_glob[sh_sd4].push_back(SparseKV{sd4c, gf_s2});
                    tw.g_s2_sub_c6[sh_sd4].push_back(SparseKV{s2s_c6_base + sd4c, gf_s2});
                }
            }
        }

        if (g_s1_in != 0.0) {
            const float gf_s1 = static_cast<float>(g_s1_in);
            tw.g_bias[static_cast<size_t>(fc.st)] += g_s1_in;
            for (int p = 0; p < kNumS1Inst; ++p) {
                const uint32_t d4c  = fc.s1_d4[p];
                const uint32_t sd4c = fc.s1_sub_d4[p];
                const uint32_t sh_d4 = d4c & 3u;
                tw.g_w_glob[sh_d4].push_back(SparseKV{d4c, gf_s1});
                tw.g_w_c6[sh_d4].push_back(SparseKV{w_c6_base + d4c, gf_s1});
                tw.g_w_fine[sh_d4].push_back(SparseKV{w_fine_base + d4c, gf_s1});
                if (sd4c != kInvalidSub) {
                    const uint32_t sh_sd4 = sd4c & 3u;
                    tw.g_w_sub_glob[sh_sd4].push_back(SparseKV{sd4c, gf_s1});
                    tw.g_w_sub_c6[sh_sd4].push_back(SparseKV{ws_c6_base + sd4c, gf_s1});
                }
            }

            if (cfg.fm_enabled) {
                for (int p = 0; p < kNumS1Inst; ++p) {
                    const float mk = fc.pat_mask[p];
                    if (mk == 0.0f) continue;
                    const uint32_t gzc  = fc.s1_gz2[p];
                    const uint32_t sgzc = fc.s1_sub_gz2[p];
                    const bool has_sub  = (sgzc != kInvalidSub);
                    const double sgn_p  = static_cast<double>(fc.s1_sgn[p]);
                    const double sgn_q  = static_cast<double>(fc.s1_sub_sgn[p]);
                    const double mk_d   = static_cast<double>(mk);

                    const uint32_t eg_base  = gzc * 6u;
                    const uint32_t ec_base  = (gz_c6_base + gzc) * 6u;
                    const uint32_t ef_base  = (gz_fine_base + gzc) * 6u;
                    const uint32_t esg_base = has_sub ? (sgzc * 6u) : 0u;
                    const uint32_t esc_base = has_sub ? ((sg_c6_base + sgzc) * 6u) : 0u;

                    for (int d = 0; d < 6; ++d) {
                        const float cm = fc.ch_mask[d];
                        if (cm == 0.0f) continue;
                        const double g_ch = g_s1_in * static_cast<double>(cm);
                        const double ge_eff = g_ch * mk_d * (fc.O[d] - mk_d * fc.o_eff[p][d]);
                        const float  ge_f   = static_cast<float>(ge_eff);
                        const uint32_t ud   = static_cast<uint32_t>(d);
                        const uint32_t sh_e = (eg_base + ud) & 3u;

                        tw.g_e_glob[sh_e].push_back(SparseKV{eg_base + ud, ge_f});
                        tw.g_e_c6[sh_e].push_back(SparseKV{ec_base + ud, ge_f});
                        if (cfg.fm_fine_enabled) {
                            tw.g_e_fine[sh_e].push_back(SparseKV{ef_base + ud, ge_f});
                        }
                        if (has_sub) {
                            const uint32_t sh_es = (esg_base + ud) & 3u;
                            tw.g_e_sub_glob[sh_es].push_back(SparseKV{esg_base + ud, ge_f});
                            tw.g_e_sub_c6[sh_es].push_back(SparseKV{esc_base + ud, ge_f});
                        }

                        if (sgn_p != 0.0) {
                            const double go_eff = g_ch * mk_d * (fc.E[d] - mk_d * fc.e_eff[p][d]);
                            const float  go_p   = static_cast<float>(sgn_p * go_eff);
                            tw.g_o_glob[sh_e].push_back(SparseKV{eg_base + ud, go_p});
                            tw.g_o_c6[sh_e].push_back(SparseKV{ec_base + ud, go_p});
                            if (cfg.fm_fine_enabled) {
                                tw.g_o_fine[sh_e].push_back(SparseKV{ef_base + ud, go_p});
                            }
                            if (has_sub && sgn_q != 0.0) {
                                const uint32_t sh_es = (esg_base + ud) & 3u;
                                const float go_q = static_cast<float>(sgn_q * go_eff);
                                tw.g_o_sub_glob[sh_es].push_back(SparseKV{esg_base + ud, go_q});
                                tw.g_o_sub_c6[sh_es].push_back(SparseKV{esc_base + ud, go_q});
                            }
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

    void apply_sharded_updates(int active_threads, const EoFmTrainConfig& cfg, bool has_pairs) {
        ++adam_step_lin_;
        const float b1 = cfg.beta1;
        const float b2 = cfg.beta2;
        if (cfg.fm_enabled) ++adam_step_fm_;
        ensure_bc_cache(b1, b2);
        const float lr_fm   = cfg.lr;
        const float lr_lin  = cfg.lr * cfg.lin_lr_mult;

        for (int st = 0; st < kNumStages; ++st) {
            double g = 0.0;
            for (int t = 0; t < active_threads; ++t) {
                g += work_[static_cast<size_t>(t)].g_bias[static_cast<size_t>(st)];
                if (has_pairs) g += pair_work_[static_cast<size_t>(t)].g_bias[static_cast<size_t>(st)];
            }
            if (g == 0.0) continue;
            const size_t stu = static_cast<size_t>(st);
            if (t_bias_[stu] < 65535u) ++t_bias_[stu];
            const uint16_t tc = t_bias_[stu];
            const float gf = static_cast<float>(g);
            float& m = m_bias_[stu];
            float& v = v_bias_[stu];
            m = b1 * m + (1.0f - b1) * gf;
            v = b2 * v + (1.0f - b2) * gf * gf;
            bias_[stu] -= lr_lin * (m * inv_bc1_at(tc)) / (std::sqrt(v * inv_bc2_at(tc)) + cfg.eps);
        }

        const int num_shards = 4;
        auto run_shard = [&](int sh) {
            ShardReduceWork& sw = shard_work_.shards[static_cast<size_t>(sh)];
            auto reduce_sharded_stamp = [&](auto member, uint32_t stage_N, int num_lvls) -> uint32_t {
                const uint32_t shard_stride = (stage_N + 3u) >> 2;
                const size_t slot_sz = static_cast<size_t>(num_lvls) * static_cast<size_t>(shard_stride);
                if (sw.stamps.size() < slot_sz) {
                    sw.stamps.assign(slot_sz, 0u);
                    sw.acc.assign(slot_sz, 0.0);
                    sw.stamp_gen = 0u;
                }
                if (++sw.stamp_gen == 0u) {
                    std::fill(sw.stamps.begin(), sw.stamps.end(), 0u);
                    sw.stamp_gen = 1u;
                }
                const uint32_t gen = sw.stamp_gen;
                sw.touched.clear();
                sw.touched_slot.clear();
                const size_t shu = static_cast<size_t>(sh);
                auto accum_vec = [&](const std::vector<SparseKV>& vec) {
                    for (const auto& kv : vec) {
                        const uint32_t k    = kv.key;
                        const uint32_t st   = k / stage_N;
                        const uint32_t cid  = k - st * stage_N;
                        const uint32_t slot = st * shard_stride + (cid >> 2);
                        if (sw.stamps[slot] != gen) {
                            sw.stamps[slot] = gen;
                            sw.acc[slot]    = static_cast<double>(kv.val);
                            sw.touched.push_back(k);
                            sw.touched_slot.push_back(slot);
                        } else {
                            sw.acc[slot] += static_cast<double>(kv.val);
                        }
                    }
                };
                for (int t = 0; t < active_threads; ++t) {
                    accum_vec((work_[static_cast<size_t>(t)].*member)[shu]);
                }
                if (has_pairs) {
                    for (int t = 0; t < active_threads; ++t) {
                        accum_vec((pair_work_[static_cast<size_t>(t)].*member)[shu]);
                    }
                }
                return gen;
            };

            auto precompute_nbrs = [&](uint32_t stage_N, int num_lvls, float smooth_alpha,
                                       const std::vector<float>& param) {
                if (smooth_alpha <= 0.0f || num_lvls <= 1) return;
                const size_t tn = sw.touched.size();
                if (sw.avg_nbr.size() < tn) {
                    sw.avg_nbr.resize(tn);
                    sw.has_nbr.resize(tn);
                }
                const uint32_t step_d = (num_lvls == kNumStages) ? 2u : 1u;
                const uint32_t nl = static_cast<uint32_t>(num_lvls);
                for (size_t i = 0; i < tn; ++i) {
                    const uint32_t k = sw.touched[i];
                    const uint32_t st  = k / stage_N;
                    const uint32_t cid = k - st * stage_N;
                    double nbr_sum = 0.0;
                    int nbr_cnt = 0;
                    if (st >= step_d) {
                        nbr_sum += static_cast<double>(param[(st - step_d) * stage_N + cid]);
                        ++nbr_cnt;
                    }
                    if (st + step_d < nl) {
                        nbr_sum += static_cast<double>(param[(st + step_d) * stage_N + cid]);
                        ++nbr_cnt;
                    }
                    sw.has_nbr[i] = (nbr_cnt > 0) ? 1u : 0u;
                    sw.avg_nbr[i] = (nbr_cnt > 0)
                        ? static_cast<float>(nbr_sum / static_cast<double>(nbr_cnt))
                        : 0.0f;
                }
            };

            auto collect_and_update_lin = [&](auto member, uint32_t stage_N, int num_lvls,
                                              std::vector<float>& param, std::vector<float>& m_vec, std::vector<float>& v_vec,
                                              std::vector<uint16_t>& t_vec,
                                              float smooth_alpha, float max_abs, double fixed_wd) {
                (void)reduce_sharded_stamp(member, stage_N, num_lvls);
                if (sw.touched.empty()) return;
                const bool do_smooth = (smooth_alpha > 0.0f && num_lvls > 1);
                if (do_smooth) precompute_nbrs(stage_N, num_lvls, smooth_alpha, param);
                const size_t tn = sw.touched.size();
                for (size_t idx = 0; idx < tn; ++idx) {
                    const uint32_t k    = sw.touched[idx];
                    const uint32_t slot = sw.touched_slot[idx];
                    const float g       = static_cast<float>(sw.acc[slot]);
                    if (t_vec[k] < 65535u) ++t_vec[k];
                    const uint16_t tc = t_vec[k];
                    float& mp = m_vec[k];
                    float& vp = v_vec[k];
                    mp = b1 * mp + (1.0f - b1) * g;
                    vp = b2 * vp + (1.0f - b2) * g * g;
                    const float mhat = mp * inv_bc1_at(tc);
                    const float vhat = vp * inv_bc2_at(tc);
                    float updated = param[k] * static_cast<float>(1.0 - static_cast<double>(lr_lin) * fixed_wd)
                                  - lr_lin * mhat / (std::sqrt(vhat) + cfg.eps);
                    if (do_smooth && sw.has_nbr[idx]) {
                        updated -= lr_lin * smooth_alpha * (updated - sw.avg_nbr[idx]);
                    }
                    param[k] = std::clamp(updated, -max_abs, max_abs);
                }
            };

            auto collect_and_update_fm = [&](auto member, uint32_t gz_N, int num_lvls,
                                             std::vector<float>& param, std::vector<float>& m_vec, std::vector<float>& v_vec,
                                             std::vector<uint16_t>& t_vec,
                                             float smooth_alpha, double base_wd) {
                const uint32_t stage_N = gz_N * 6u;
                (void)reduce_sharded_stamp(member, stage_N, num_lvls);
                if (sw.touched.empty()) return;
                const bool do_smooth = (smooth_alpha > 0.0f && num_lvls > 1);
                if (do_smooth) precompute_nbrs(stage_N, num_lvls, smooth_alpha, param);
                constexpr double kArdMult[6] = {1.0, 1.0, 1.0, 1.5, 2.0, 2.5};
                const size_t tn = sw.touched.size();
                for (size_t idx = 0; idx < tn; ++idx) {
                    const uint32_t k    = sw.touched[idx];
                    const uint32_t slot = sw.touched_slot[idx];
                    const uint32_t d    = k % 6u;
                    const float g       = static_cast<float>(sw.acc[slot]);
                    if (t_vec[k] < 65535u) ++t_vec[k];
                    const uint16_t tc = t_vec[k];
                    float& mp = m_vec[k];
                    float& vp = v_vec[k];
                    mp = b1 * mp + (1.0f - b1) * g;
                    vp = b2 * vp + (1.0f - b2) * g * g;
                    const float mhat = mp * inv_bc1_at(tc);
                    const float vhat = vp * inv_bc2_at(tc);
                    const double wd  = base_wd * kArdMult[d];
                    float updated = param[k] * static_cast<float>(1.0 - static_cast<double>(lr_fm) * wd)
                                  - lr_fm * mhat / (std::sqrt(vhat) + cfg.eps);
                    if (do_smooth && sw.has_nbr[idx]) {
                        updated -= lr_fm * smooth_alpha * (updated - sw.avg_nbr[idx]);
                    }
                    param[k] = std::clamp(updated, -0.85f, 0.85f);
                }
            };

            // Stage-1 linear
            collect_and_update_lin(&ThreadGrad::g_w_sub_glob, n_s1_sub_d4_, 1,          w_sub_glob_, m_w_sub_glob_, v_w_sub_glob_, t_w_sub_glob_, 0.0f,                  12.0f, 1e-5);
            collect_and_update_lin(&ThreadGrad::g_w_glob,     n_s1_d4_,     1,          w_glob_,     m_w_glob_,     v_w_glob_,     t_w_glob_,     0.0f,                  12.0f, 2e-5);
            collect_and_update_lin(&ThreadGrad::g_w_sub_c6,   n_s1_sub_d4_, kNumCoarse, w_sub_c6_,   m_w_sub_c6_,   v_w_sub_c6_,   t_w_sub_c6_,   cfg.smooth_alpha_lin,  12.0f, 4e-5);
            collect_and_update_lin(&ThreadGrad::g_w_c6,       n_s1_d4_,     kNumCoarse, w_c6_,       m_w_c6_,       v_w_c6_,       t_w_c6_,       cfg.smooth_alpha_lin,  12.0f, 6e-5);
            collect_and_update_lin(&ThreadGrad::g_w_fine,     n_s1_d4_,     kNumStages, w_fine_,     m_w_fine_,     v_w_fine_,     t_w_fine_,     cfg.smooth_alpha_lin,  12.0f, 2.5e-4);

            // Stage-2 linear
            collect_and_update_lin(&ThreadGrad::g_s2_sub_glob, n_s2_sub_d4_, 1,          s2_sub_glob_, m_s2_sub_glob_, v_s2_sub_glob_, t_s2_sub_glob_, 0.0f,                 15.0f, 1e-5);
            collect_and_update_lin(&ThreadGrad::g_s2_glob,     n_s2_d4_,     1,          s2_glob_,     m_s2_glob_,     v_s2_glob_,     t_s2_glob_,     0.0f,                 15.0f, 2e-5);
            collect_and_update_lin(&ThreadGrad::g_s2_sub_c6,   n_s2_sub_d4_, kNumCoarse, s2_sub_c6_,   m_s2_sub_c6_,   v_s2_sub_c6_,   t_s2_sub_c6_,   cfg.smooth_alpha_lin, 15.0f, 4e-5);
            collect_and_update_lin(&ThreadGrad::g_s2_c6,       n_s2_d4_,     kNumCoarse, s2_c6_,       m_s2_c6_,       v_s2_c6_,       t_s2_c6_,       cfg.smooth_alpha_lin, 15.0f, 6e-5);
            collect_and_update_lin(&ThreadGrad::g_s2_fine,     n_s2_d4_,     kNumStages, s2_fine_,     m_s2_fine_,     v_s2_fine_,     t_s2_fine_,     cfg.smooth_alpha_lin, 15.0f, 2.5e-4);

            // VMob
            collect_and_update_lin(&ThreadGrad::g_vm_mob, kVmobStride, kNumStages, vmob_mob_, m_vm_mob_, v_vm_mob_, t_vm_mob_, cfg.smooth_alpha_lin, 15.5f, 5e-4);
            collect_and_update_lin(&ThreadGrad::g_vm_pot, kVmobStride, kNumStages, vmob_pot_, m_vm_pot_, v_vm_pot_, t_vm_pot_, cfg.smooth_alpha_lin, 15.5f, 5e-4);

            // Stage-1 EO-FM
            if (cfg.fm_enabled) {
                collect_and_update_fm(&ThreadGrad::g_e_sub_glob, n_s1_sub_gz2_, 1,          e_sub_glob_, m_e_sub_glob_, v_e_sub_glob_, t_e_sub_glob_, 0.0f,                2e-5);
                collect_and_update_fm(&ThreadGrad::g_e_glob,     n_s1_gz2_,     1,          e_glob_,     m_e_glob_,     v_e_glob_,     t_e_glob_,     0.0f,                5e-5);
                collect_and_update_fm(&ThreadGrad::g_e_sub_c6,   n_s1_sub_gz2_, kNumCoarse, e_sub_c6_,   m_e_sub_c6_,   v_e_sub_c6_,   t_e_sub_c6_,   cfg.smooth_alpha_fm, 1e-4);
                collect_and_update_fm(&ThreadGrad::g_e_c6,       n_s1_gz2_,     kNumCoarse, e_c6_,       m_e_c6_,       v_e_c6_,       t_e_c6_,       cfg.smooth_alpha_fm, 2e-4);
                collect_and_update_fm(&ThreadGrad::g_o_sub_glob, n_s1_sub_gz2_, 1,          o_sub_glob_, m_o_sub_glob_, v_o_sub_glob_, t_o_sub_glob_, 0.0f,                2e-5);
                collect_and_update_fm(&ThreadGrad::g_o_glob,     n_s1_gz2_,     1,          o_glob_,     m_o_glob_,     v_o_glob_,     t_o_glob_,     0.0f,                5e-5);
                collect_and_update_fm(&ThreadGrad::g_o_sub_c6,   n_s1_sub_gz2_, kNumCoarse, o_sub_c6_,   m_o_sub_c6_,   v_o_sub_c6_,   t_o_sub_c6_,   cfg.smooth_alpha_fm, 1e-4);
                collect_and_update_fm(&ThreadGrad::g_o_c6,       n_s1_gz2_,     kNumCoarse, o_c6_,       m_o_c6_,       v_o_c6_,       t_o_c6_,       cfg.smooth_alpha_fm, 2e-4);
                if (cfg.fm_fine_enabled) {
                    collect_and_update_fm(&ThreadGrad::g_e_fine, n_s1_gz2_, kNumStages, e_fine_, m_e_fine_, v_e_fine_, t_e_fine_, cfg.smooth_alpha_fm, 5e-4);
                    collect_and_update_fm(&ThreadGrad::g_o_fine, n_s1_gz2_, kNumStages, o_fine_, m_o_fine_, v_o_fine_, t_o_fine_, cfg.smooth_alpha_fm, 5e-4);
                }
            }
        };

        if (active_threads == 1) {
            for (int sh = 0; sh < num_shards; ++sh) run_shard(sh);
        } else {
            ensure_pool(active_threads);
            pool_.ptr->run([&](int tid) {
                for (int sh = tid; sh < num_shards; sh += active_threads) {
                    run_shard(sh);
                }
            });
        }
    }

    static constexpr size_t kBcCacheSize = 16384u;
    void ensure_bc_cache(float beta1, float beta2) {
        if (cached_beta1_ == beta1 && cached_beta2_ == beta2 && inv_bc1_.size() == kBcCacheSize) return;
        inv_bc1_.assign(kBcCacheSize, 1.0f);
        inv_bc2_.assign(kBcCacheSize, 1.0f);
        double p1 = 1.0, p2 = 1.0;
        for (size_t t = 1; t < kBcCacheSize; ++t) {
            p1 *= static_cast<double>(beta1);
            p2 *= static_cast<double>(beta2);
            inv_bc1_[t] = static_cast<float>(1.0 / std::max(1e-12, 1.0 - p1));
            inv_bc2_[t] = static_cast<float>(1.0 / std::max(1e-12, 1.0 - p2));
        }
        cached_beta1_ = beta1;
        cached_beta2_ = beta2;
    }
    float inv_bc1_at(uint16_t tc) const noexcept {
        return inv_bc1_[std::min<size_t>(tc, kBcCacheSize - 1u)];
    }
    float inv_bc2_at(uint16_t tc) const noexcept {
        return inv_bc2_[std::min<size_t>(tc, kBcCacheSize - 1u)];
    }

    uint64_t seed_         = 0xE6B00001ULL;
    uint32_t n_s1_d4_      = 0;
    uint32_t n_s1_gz2_     = 0;
    uint32_t n_s2_d4_      = 0;
    uint32_t n_s1_sub_d4_  = 0;
    uint32_t n_s1_sub_gz2_ = 0;
    uint32_t n_s2_sub_d4_  = 0;
    uint64_t adam_step_lin_ = 0;
    uint64_t adam_step_fm_  = 0;
    float    cached_beta1_  = -1.0f;
    float    cached_beta2_  = -1.0f;
    std::vector<float> inv_bc1_, inv_bc2_;

    std::vector<float> w_glob_, m_w_glob_, v_w_glob_;
    std::vector<float> w_c6_, m_w_c6_, v_w_c6_;
    std::vector<float> w_fine_, m_w_fine_, v_w_fine_;
    std::vector<float> w_sub_glob_, m_w_sub_glob_, v_w_sub_glob_;
    std::vector<float> w_sub_c6_, m_w_sub_c6_, v_w_sub_c6_;
    std::vector<uint16_t> t_w_glob_, t_w_c6_, t_w_fine_, t_w_sub_glob_, t_w_sub_c6_;

    std::vector<float> e_glob_, m_e_glob_, v_e_glob_;
    std::vector<float> e_c6_, m_e_c6_, v_e_c6_;
    std::vector<float> e_fine_, m_e_fine_, v_e_fine_;
    std::vector<float> e_sub_glob_, m_e_sub_glob_, v_e_sub_glob_;
    std::vector<float> e_sub_c6_, m_e_sub_c6_, v_e_sub_c6_;
    std::vector<uint16_t> t_e_glob_, t_e_c6_, t_e_fine_, t_e_sub_glob_, t_e_sub_c6_;

    std::vector<float> o_glob_, m_o_glob_, v_o_glob_;
    std::vector<float> o_c6_, m_o_c6_, v_o_c6_;
    std::vector<float> o_fine_, m_o_fine_, v_o_fine_;
    std::vector<float> o_sub_glob_, m_o_sub_glob_, v_o_sub_glob_;
    std::vector<float> o_sub_c6_, m_o_sub_c6_, v_o_sub_c6_;
    std::vector<uint16_t> t_o_glob_, t_o_c6_, t_o_fine_, t_o_sub_glob_, t_o_sub_c6_;

    std::vector<float> s2_glob_, m_s2_glob_, v_s2_glob_;
    std::vector<float> s2_c6_, m_s2_c6_, v_s2_c6_;
    std::vector<float> s2_fine_, m_s2_fine_, v_s2_fine_;
    std::vector<float> s2_sub_glob_, m_s2_sub_glob_, v_s2_sub_glob_;
    std::vector<float> s2_sub_c6_, m_s2_sub_c6_, v_s2_sub_c6_;
    std::vector<uint16_t> t_s2_glob_, t_s2_c6_, t_s2_fine_, t_s2_sub_glob_, t_s2_sub_c6_;

    std::vector<float> vmob_mob_, m_vm_mob_, v_vm_mob_;
    std::vector<float> vmob_pot_, m_vm_pot_, v_vm_pot_;
    std::vector<float> bias_, m_bias_, v_bias_;
    std::vector<float> var_fp_, m_var_, v_var_;
    std::vector<uint16_t> t_vm_mob_, t_vm_pot_, t_bias_, t_var_;

    std::array<double, kNumStages> stage_scale_{};
    std::array<double, kNumStages> stage_bias_off_{};

    std::vector<uint32_t> cnt_w_glob_, cnt_w_c6_, cnt_w_fine_, cnt_w_sub_glob_, cnt_w_sub_c6_;
    std::vector<uint32_t> cnt_gz_glob_, cnt_gz_c6_, cnt_gz_fine_, cnt_gz_sub_glob_, cnt_gz_sub_c6_;
    std::vector<uint32_t> cnt_s2_glob_, cnt_s2_c6_, cnt_s2_fine_, cnt_s2_sub_glob_, cnt_s2_sub_c6_;

    struct CopyResetPool {
        std::unique_ptr<detail::LocalTrainerPool> ptr;
        CopyResetPool() = default;
        CopyResetPool(const CopyResetPool&) {}
        CopyResetPool& operator=(const CopyResetPool&) { ptr.reset(); return *this; }
        CopyResetPool(CopyResetPool&&) noexcept = default;
        CopyResetPool& operator=(CopyResetPool&&) noexcept = default;
    };

    struct ShardReduceWork {
        std::vector<uint32_t> stamps;
        std::vector<double>   acc;
        std::vector<uint32_t> touched;
        std::vector<uint32_t> touched_slot;
        std::vector<float>    avg_nbr;
        std::vector<uint8_t>  has_nbr;
        uint32_t              stamp_gen = 0u;
    };

    struct CopyResetShardWork {
        std::array<ShardReduceWork, 4> shards;
        CopyResetShardWork() = default;
        CopyResetShardWork(const CopyResetShardWork&) {}
        CopyResetShardWork& operator=(const CopyResetShardWork&) {
            for (auto& s : shards) s = ShardReduceWork{};
            return *this;
        }
        CopyResetShardWork(CopyResetShardWork&&) noexcept = default;
        CopyResetShardWork& operator=(CopyResetShardWork&&) noexcept = default;
    };

    void ensure_pool(int active_threads) {
        if (active_threads > 1 && (!pool_.ptr || pool_.ptr->num_threads() != active_threads)) {
            pool_.ptr = std::make_unique<detail::LocalTrainerPool>(active_threads);
        }
    }

    std::vector<ThreadGrad> work_;
    std::vector<ThreadGrad> pair_work_;
    CopyResetPool           pool_;
    CopyResetShardWork      shard_work_;
};

} // namespace p2c::train
