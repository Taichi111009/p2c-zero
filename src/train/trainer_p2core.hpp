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
    bool     use_pcg          = false;
    int      pcg_outer        = 8;
    int      pcg_inner        = 15;
    uint64_t tail_window      = 8000000ULL;
    float    old_weight       = 0.25f;
    float    d4_leaf_weight   = 0.15f;
    bool     skip_d4_leaves   = false;
    bool     pcg_close_weight = false;
    float    pcg_wdl_alpha    = 0.15f;
    float    pcg_lam0         = 3.0f;
    float    pcg_lameven      = 16.0f;
    float    pcg_lamodd       = 2.0f;
    uint64_t extra_tail_window    = 0ULL;
    float    extra_weight         = 1.0f;
    bool     extra_skip_d4_leaves = false;
    bool     no_d4_leaf_boost     = false;
    uint64_t seed           = 0xC0DE6401ULL;
};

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
};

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
    static constexpr bool kHasSurplus    = EvalT::kHasSurplus;
    static constexpr int  kSurplusStates = EvalT::kSurplusStates;
    static constexpr int  kNumCoarse     = 6;

    explicit P2CoreTrainerT(uint64_t seed = 0xC0DE6401ULL) : rng_(seed) {}

    P2CorePipelineReport train_from_ring_v2(const MmapRingBufferV2& ring,
                                            const std::string& out_path,
                                            const P2CoreTrainConfig& cfg,
                                            const MmapRingBufferV2* extra_ring = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        P2CorePipelineReport rep{};

        const uint64_t N1 = ring.size();
        const uint64_t N2 = (extra_ring != nullptr) ? extra_ring->size() : 0ULL;
        const uint64_t start2 = (N2 > 0ULL && cfg.extra_tail_window > 0ULL && N2 > cfg.extra_tail_window)
            ? ((N2 - cfg.extra_tail_window) & ~1ULL) : 0ULL;
        const uint64_t N2_eff = (N2 > start2) ? (N2 - start2) : 0ULL;
        const uint64_t total_n = N1 + N2_eff;
        if (total_n < 16ULL) return rep;

        auto at_merged = [&](uint64_t gidx) -> const Sample32& {
            return (gidx < N1) ? ring.at(gidx) : extra_ring->at(start2 + (gidx - N1));
        };
        auto is_extra_idx = [&](uint64_t gidx) noexcept -> bool {
            return gidx >= N1;
        };
        auto sample_weight_and_target = [&](uint64_t gidx, const Sample32& s, double& target_d) noexcept -> double {
            double wt = EoFmTrainer::compute_sample_weight_and_target(s, target_d);
            if (cfg.no_d4_leaf_boost && ((s.flags & S32_IS_LEAF_RESEARCH) != 0u)) {
                wt /= 1.35;
            }
            if (is_extra_idx(gidx)) {
                wt *= static_cast<double>(cfg.extra_weight);
            }
            return wt;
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
                    const int pk = ts.num_cells - 2; // 10->8, 9->7
                    const uint32_t psc = pow3[pk];
                    pmap.type_p_cnt[static_cast<size_t>(tid)] = psc;
                    p_cur += psc;

                    std::vector<int> keep_pos;
                    if (tid == 4 || (EvalT::kPatternVer >= 2 && tid == 15)) {
                        // Corner2x5 & MidWedge10: keep symmetric 2x4 block (indices 0,1,2,3 and 5,6,7,8)
                        keep_pos = {0, 1, 2, 3, 5, 6, 7, 8};
                    } else {
                        for (int i = 0; i < pk; ++i) keep_pos.push_back(i);
                    }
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
                return (std::abs(diff) <= cfg.huber_delta)
                    ? diff : (diff > 0.0f ? cfg.huber_delta : -cfg.huber_delta);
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

        const uint64_t recent_start = (cfg.recent_window > 0 && total_n > cfg.recent_window)
            ? (total_n - cfg.recent_window) : 0ULL;

        for (uint64_t i = 0; i < total_n; ++i) {
            const Sample32& s = at_merged(i);
            if (s.weight_q8 == 0u || (s.P == 0ULL && s.O == 0ULL)) continue;
            const bool from_extra = is_extra_idx(i);
            const uint64_t pair_id = from_extra
                ? (((N1 + 1ULL) >> 1) + ((start2 + (i - N1)) >> 1))
                : (i >> 1);
            const uint64_t h = splitmix64(pair_id ^ 0x9E3779B97F4A7C15ULL);
            const bool is_val = ((h % 20ULL) == 0ULL);
            const bool skip_single = from_extra && cfg.extra_skip_d4_leaves && ((s.flags & S32_IS_LEAF_RESEARCH) != 0u);
            if (!skip_single) {
                if (is_val) {
                    val_idx.push_back(i);
                } else {
                    train_idx.push_back(i);
                    if (i >= recent_start) recent_idx.push_back(i);
                    else                   old_idx.push_back(i);
                }
            }
            // Detect valid Sample32Pair at even index within its own ring (never cross ring boundary)
            const bool is_even_in_ring  = from_extra ? (((start2 + (i - N1)) & 1ULL) == 0ULL) : ((i & 1ULL) == 0ULL);
            const bool has_next_in_ring = from_extra ? (i + 1ULL < total_n) : (i + 1ULL < N1);
            if (is_even_in_ring && has_next_in_ring && s.pair_salt != 0u) {
                const Sample32& s2 = at_merged(i + 1ULL);
                if (s2.weight_q8 > 0u && s2.pair_salt == s.pair_salt &&
                    s.ply == s2.ply && std::abs(static_cast<int>(s.root_q_q8) - static_cast<int>(s2.root_q_q8)) >= 256) {
                    if (is_val) val_pairs.push_back(i);
                    else        train_pairs.push_back(i);
                }
            }
        }
        std::printf("TrainP2CoreData: primary=%llu extra=%llu (skip_d4=%d extra_w=%.2f) train=%llu val=%llu pairs=%llu\n",
                    static_cast<unsigned long long>(N1),
                    static_cast<unsigned long long>(N2_eff),
                    cfg.extra_skip_d4_leaves ? 1 : 0,
                    static_cast<double>(cfg.extra_weight),
                    static_cast<unsigned long long>(train_idx.size()),
                    static_cast<unsigned long long>(val_idx.size()),
                    static_cast<unsigned long long>(train_pairs.size() + val_pairs.size()));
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
                                      float g_out[kNumGroups], int disc_p = 0) noexcept -> float {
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

        auto evaluate_val = [&](bool use_nl, std::vector<double>* per_stage_mae = nullptr) -> P2CoreValReport {
            P2CoreValReport vr{};
            double sum_abs = 0.0, sum_sq = 0.0, mid_abs = 0.0;
            uint64_t mid_n = 0;
            std::vector<double> st_abs(static_cast<size_t>(n_stages), 0.0);
            std::vector<uint64_t> st_n(static_cast<size_t>(n_stages), 0u);

            for (uint64_t idx : val_idx) {
                const Sample32& s = at_merged(idx);
                double target = 0.0;
                (void)EoFmTrainer::compute_sample_weight_and_target(s, target);
                const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                const int st_id = stage_of(ply);
                uint16_t eff[kNumPatterns];
                EvalT::extract_indices(s.P, s.O, eff);
                float g[kNumGroups];
                float pred = forward_hpf_linear(st_id, eff, g, bb::popcount(s.P));
                if (use_nl && stages[static_cast<size_t>(st_id)].nl_enabled) {
                    float a[kNlHidden], sv[kNlHidden];
                    pred += forward_nl(stages[static_cast<size_t>(st_id)], g, a, sv);
                }
                const double err = std::abs(static_cast<double>(pred) - target);
                sum_abs += err;
                sum_sq  += err * err;
                st_abs[static_cast<size_t>(st_id)] += err;
                st_n[static_cast<size_t>(st_id)]   += 1ULL;
                if (ply >= 20 && ply <= 30) { mid_abs += err; ++mid_n; }
            }
            uint64_t p_ok = 0, p_tot = 0;
            const size_t vp_lim = std::min<size_t>(val_pairs.size(), 20000u);
            for (size_t i = 0; i < vp_lim; ++i) {
                const Sample32& s1 = at_merged(val_pairs[i]);
                const Sample32& s2 = at_merged(val_pairs[i] + 1ULL);
                const int ply = std::clamp<int>(static_cast<int>(s1.ply), 0, EvalT::kNumPlies - 1);
                const int st_id = stage_of(ply);
                uint16_t e1[kNumPatterns], e2[kNumPatterns];
                EvalT::extract_indices(s1.P, s1.O, e1);
                EvalT::extract_indices(s2.P, s2.O, e2);
                float g1[kNumGroups], g2[kNumGroups];
                float p1 = forward_hpf_linear(st_id, e1, g1, bb::popcount(s1.P));
                float p2 = forward_hpf_linear(st_id, e2, g2, bb::popcount(s2.P));
                if (use_nl && stages[static_cast<size_t>(st_id)].nl_enabled) {
                    float a[kNlHidden], sv[kNlHidden];
                    p1 += forward_nl(stages[static_cast<size_t>(st_id)], g1, a, sv);
                    p2 += forward_nl(stages[static_cast<size_t>(st_id)], g2, a, sv);
                }
                const double sg1 = ((s1.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0 : 1.0;
                const double sg2 = ((s2.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0 : 1.0;
                const double dv  = sg1 * p1 - sg2 * p2;
                if ((s1.root_q_q8 > s2.root_q_q8 && dv > 0.0) ||
                    (s2.root_q_q8 > s1.root_q_q8 && dv < 0.0)) ++p_ok;
                ++p_tot;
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
        const int n_threads = std::max(1, cfg.num_threads);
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

        if (cfg.use_pcg) {
            // =================================================================
            // Phase 1 (PCG): Flat-N D4-Canonical IRLS-PCG with Graph Laplacian
            // =================================================================
            std::array<uint32_t, 11> pow3_arr{};
            pow3_arr[0] = 1u;
            for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;

            std::vector<uint32_t> raw_to_canon(kTotalStates, 0u);
            std::vector<uint16_t> raw_to_local_canon(kTotalStates, 0u);
            std::array<uint32_t, kNumTypes> type_canon_off{};
            std::vector<uint8_t> canon_is_large;
            canon_is_large.reserve(220000u);

            uint32_t num_canon = 0u;
            for (int tid = 0; tid < kNumTypes; ++tid) {
                const auto& ts = tbl.types[static_cast<size_t>(tid)];
                const int k = ts.num_cells;
                const uint32_t sc = ts.state_count;
                const uint8_t is_large = (k >= 9) ? 1u : 0u;
                type_canon_off[static_cast<size_t>(tid)] = num_canon;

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
                        canon_is_large.push_back(is_large);
                    }
                    const uint32_t lid = rep_to_local[cp];
                    raw_to_local_canon[ts.w_offset + s] = static_cast<uint16_t>(lid);
                    raw_to_canon[ts.w_offset + s]       = num_canon + lid;
                }
                num_canon += local_cnt;
            }

            std::array<uint32_t, kNumPatterns> pat_canon_off{};
            for (int p = 0; p < kNumPatterns; ++p) {
                pat_canon_off[static_cast<size_t>(p)] = type_canon_off[tbl.pats[static_cast<size_t>(p)].type_id];
            }

            const size_t C      = static_cast<size_t>(num_canon);
            const size_t S_surp = kHasSurplus ? static_cast<size_t>(kSurplusStates) : 0u;
            const size_t stride = C + 1u + S_surp; // [0..C-1] canonical, [C] bias, [C+1..C+65] surplus (v2)
            const size_t P_tot  = static_cast<size_t>(n_stages) * stride;

            // Build stage-contiguous CompactSample array (parallel extraction)
            struct CompactSample {
                uint16_t local_canon[kNumPatterns];
                float    target;
                float    base_weight;
                uint8_t  stage;
                uint8_t  is_endgame;
                uint8_t  disc_p;
                uint8_t  pad;
            };

            const uint64_t tail_start = (cfg.tail_window > 0ULL && total_n > cfg.tail_window)
                ? (total_n - cfg.tail_window) : 0ULL;

            std::vector<std::vector<CompactSample>> t_samples(static_cast<size_t>(n_threads));
            std::vector<std::vector<size_t>> t_stage_cnt(static_cast<size_t>(n_threads),
                                                         std::vector<size_t>(static_cast<size_t>(n_stages), 0u));
            {
                auto extract_worker = [&](int tid) {
                    const size_t i0 = (train_idx.size() * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                    const size_t i1 = (train_idx.size() * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                    auto& out = t_samples[static_cast<size_t>(tid)];
                    auto& scnt = t_stage_cnt[static_cast<size_t>(tid)];
                    out.reserve(i1 - i0);
                    uint16_t eff[kNumPatterns];
                    for (size_t k = i0; k < i1; ++k) {
                        const uint64_t idx = train_idx[k];
                        const Sample32& s = at_merged(idx);
                        const bool is_old = (cfg.tail_window > 0ULL && idx < tail_start);
                        if (is_old && cfg.old_weight <= 0.0f) continue;
                        const bool is_d4_leaf = ((s.flags & S32_IS_LEAF_RESEARCH) != 0u);
                        if (is_d4_leaf && (cfg.skip_d4_leaves || cfg.d4_leaf_weight <= 0.0f)) continue;

                        double target_d = 0.0;
                        double wt = EoFmTrainer::compute_sample_weight_and_target(s, target_d);
                        if (is_d4_leaf) {
                            // Abolish 1.35x amplification on d=4 leaves and apply d4_leaf_weight
                            wt = (wt / 1.35) * static_cast<double>(cfg.d4_leaf_weight);
                        }
                        if (is_extra_idx(idx)) {
                            wt *= static_cast<double>(cfg.extra_weight);
                        }
                        if (is_old) {
                            wt *= static_cast<double>(cfg.old_weight);
                        }
                        if (wt <= 0.0) continue;

                        const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                        const int st_id = stage_of(ply);
                        EvalT::extract_indices(s.P, s.O, eff);

                        CompactSample cs{};
                        for (int p = 0; p < kNumPatterns; ++p) {
                            cs.local_canon[p] = raw_to_local_canon[tbl.w_off[static_cast<size_t>(p)] + eff[p]];
                        }
                        cs.target      = static_cast<float>(target_d);
                        cs.base_weight = static_cast<float>(wt);
                        cs.stage       = static_cast<uint8_t>(st_id);
                        cs.is_endgame  = (ply >= 40) ? 1u : 0u;
                        cs.disc_p      = static_cast<uint8_t>(bb::popcount(s.P));
                        cs.pad         = 0u;
                        out.push_back(cs);
                        ++scnt[static_cast<size_t>(st_id)];
                    }
                };
                if (n_threads == 1) {
                    extract_worker(0);
                } else {
                    std::vector<std::thread> ths;
                    ths.reserve(static_cast<size_t>(n_threads));
                    for (int t = 0; t < n_threads; ++t) ths.emplace_back(extract_worker, t);
                    for (auto& th : ths) th.join();
                }
            }

            std::vector<size_t> stage_off(static_cast<size_t>(n_stages + 1), 0u);
            for (int st = 0; st < n_stages; ++st) {
                size_t sum_c = 0u;
                for (int t = 0; t < n_threads; ++t) sum_c += t_stage_cnt[static_cast<size_t>(t)][static_cast<size_t>(st)];
                stage_off[static_cast<size_t>(st + 1)] = stage_off[static_cast<size_t>(st)] + sum_c;
            }
            const size_t N_pcg = stage_off[static_cast<size_t>(n_stages)];
            std::vector<CompactSample> samples(N_pcg);
            {
                std::vector<size_t> cursor(stage_off.begin(), stage_off.begin() + n_stages);
                for (int t = 0; t < n_threads; ++t) {
                    for (const auto& cs : t_samples[static_cast<size_t>(t)]) {
                        samples[cursor[cs.stage]++] = cs;
                    }
                    std::vector<CompactSample>().swap(t_samples[static_cast<size_t>(t)]);
                }
            }

            // Regularization schedules
            std::vector<float> lam0_arr(C, 0.0f);
            std::vector<float> lameven_arr(C, 0.0f);
            for (size_t j = 0; j < C; ++j) {
                const bool lg = (canon_is_large[j] != 0u);
                lam0_arr[j]    = lg ? cfg.pcg_lam0 : (cfg.pcg_lam0 * (2.0f / 3.0f));
                lameven_arr[j] = lg ? cfg.pcg_lameven : (cfg.pcg_lameven * 0.5f);
            }
            std::vector<float> lamodd_edge(static_cast<size_t>(std::max(0, n_stages - 1)), 0.0f);
            for (int s = 0; s + 1 < n_stages; ++s) {
                const int eff_ply = is_60 ? s : ((s * 60) / EvalT::kDefaultStages);
                const float mult = (eff_ply < 20) ? 2.0f : ((eff_ply < 40) ? 1.0f : 0.25f);
                lamodd_edge[static_cast<size_t>(s)] = cfg.pcg_lamodd * mult;
            }
            constexpr float kBiasL2 = 1.0e-3f;

            // Contiguous stage partition across threads
            std::vector<int> t_st_begin(static_cast<size_t>(n_threads), 0);
            std::vector<int> t_st_end(static_cast<size_t>(n_threads), 0);
            for (int t = 0; t < n_threads; ++t) {
                t_st_begin[static_cast<size_t>(t)] = (n_stages * t) / n_threads;
                t_st_end[static_cast<size_t>(t)]   = (n_stages * (t + 1)) / n_threads;
            }

            auto run_stage_parallel = [&](auto&& fn) {
                if (n_threads == 1) {
                    fn(0, 0, n_stages);
                } else {
                    std::vector<std::thread> ths;
                    ths.reserve(static_cast<size_t>(n_threads));
                    for (int t = 0; t < n_threads; ++t) {
                        ths.emplace_back(fn, t, t_st_begin[static_cast<size_t>(t)], t_st_end[static_cast<size_t>(t)]);
                    }
                    for (auto& th : ths) th.join();
                }
            };

            const bool  use_close_w   = cfg.pcg_close_weight;
            const float mid_wdl_alpha = std::clamp(cfg.pcg_wdl_alpha, 0.0f, 1.0f);
            auto pcg_sample_eval = [use_close_w, mid_wdl_alpha](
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
                auto softplus = [](float x) noexcept -> float {
                    return (x > 20.0f) ? x : ((x < -20.0f) ? std::exp(x) : std::log1p(std::exp(x)));
                };
                const float l_wdl = 4.0f * tau * tau * (softplus(a) - softplus(b) - py * (a - b));
                const float g_wdl = 4.0f * tau * (pv - py);
                const float h_wdl = 4.0f * std::max(pv * (1.0f - pv), 1.0e-4f);

                out_loss = W * ((1.0f - awdl) * l_hub + awdl * l_wdl);
                out_g    = W * ((1.0f - awdl) * g_hub + awdl * g_wdl);
                out_h    = W * ((1.0f - awdl) * h_hub + awdl * h_wdl);
            };

            std::vector<float> w_vec(P_tot, 0.0f);
            std::vector<float> dw_vec(P_tot, 0.0f);
            std::vector<float> r_vec(P_tot, 0.0f);
            std::vector<float> z_vec(P_tot, 0.0f);
            std::vector<float> p_vec(P_tot, 0.0f);
            std::vector<float> Ap_vec(P_tot, 0.0f);
            std::vector<float> diag_inv(P_tot, 1.0f);
            std::vector<float> h_arr(N_pcg, 0.0f);

            auto eval_objective = [&](const std::vector<float>& wv) -> double {
                std::vector<double> t_obj(static_cast<size_t>(n_threads), 0.0);
                run_stage_parallel([&](int tid, int s0, int s1) {
                    double acc = 0.0;
                    for (int st = s0; st < s1; ++st) {
                        const float* ws = wv.data() + static_cast<size_t>(st) * stride;
                        const size_t b0 = stage_off[static_cast<size_t>(st)];
                        const size_t b1 = stage_off[static_cast<size_t>(st + 1)];
                        for (size_t i = b0; i < b1; ++i) {
                            const auto& cs = samples[i];
                            float pred = ws[C];
                            if constexpr (kHasSurplus) pred += ws[C + 1u + cs.disc_p];
                            for (int p = 0; p < kNumPatterns; ++p) {
                                pred += ws[pat_canon_off[static_cast<size_t>(p)] + cs.local_canon[p]];
                            }
                            float li = 0.0f, gi = 0.0f, hi = 0.0f;
                            pcg_sample_eval(pred, cs.target, cs.base_weight, cs.is_endgame != 0u, li, gi, hi);
                            acc += static_cast<double>(li);
                        }
                        // Regularization energy
                        double reg = 0.5 * static_cast<double>(kBiasL2) * static_cast<double>(ws[C]) * static_cast<double>(ws[C]);
                        const float* ws_p2 = (st + 2 < n_stages) ? (wv.data() + static_cast<size_t>(st + 2) * stride) : nullptr;
                        const float* ws_p1 = (st + 1 < n_stages) ? (wv.data() + static_cast<size_t>(st + 1) * stride) : nullptr;
                        const float l_odd = (st + 1 < n_stages) ? lamodd_edge[static_cast<size_t>(st)] : 0.0f;
                        for (size_t j = 0; j < C; ++j) {
                            const float vj = ws[j];
                            reg += 0.5 * static_cast<double>(lam0_arr[j]) * static_cast<double>(vj) * static_cast<double>(vj);
                            if (ws_p2) {
                                const float d2 = ws_p2[j] - vj;
                                reg += 0.5 * static_cast<double>(lameven_arr[j]) * static_cast<double>(d2) * static_cast<double>(d2);
                            }
                            if (ws_p1) {
                                const float d1 = ws_p1[j] - vj;
                                reg += 0.5 * static_cast<double>(l_odd) * static_cast<double>(d1) * static_cast<double>(d1);
                            }
                        }
                        if constexpr (kHasSurplus) {
                            const float s_l2 = cfg.pcg_lam0 * 0.25f;
                            const float s_le = cfg.pcg_lameven * 0.5f;
                            for (size_t k = 0; k < S_surp; ++k) {
                                const size_t j = C + 1u + k;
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
                return total;
            };

            auto eval_val_pcg = [&](const std::vector<float>& wv,
                                    double& out_mae, double& out_close_mae,
                                    double& out_mid20_30, double& out_val_slope,
                                    double& out_pair_acc) {
                double sum_abs = 0.0, close_abs = 0.0, mid_abs = 0.0;
                double sum_y = 0.0, sum_p = 0.0, sum_yp = 0.0, sum_pp = 0.0;
                uint64_t n_all = 0u, n_close = 0u, n_mid = 0u;
                uint16_t eff[kNumPatterns];
                for (uint64_t idx : val_idx) {
                    const Sample32& s = at_merged(idx);
                    double target = 0.0;
                    (void)EoFmTrainer::compute_sample_weight_and_target(s, target);
                    const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                    const int st_id = stage_of(ply);
                    EvalT::extract_indices(s.P, s.O, eff);
                    const float* ws = wv.data() + static_cast<size_t>(st_id) * stride;
                    float pred = ws[C];
                    if constexpr (kHasSurplus) pred += ws[C + 1u + static_cast<size_t>(bb::popcount(s.P))];
                    for (int p = 0; p < kNumPatterns; ++p) {
                        pred += ws[raw_to_canon[tbl.w_off[static_cast<size_t>(p)] + eff[p]]];
                    }
                    const double pd  = static_cast<double>(pred);
                    const double err = std::abs(pd - target);
                    sum_abs += err;
                    sum_y   += target;
                    sum_p   += pd;
                    sum_yp  += target * pd;
                    sum_pp  += pd * pd;
                    ++n_all;
                    if (ply >= 30 && ply <= 39) {
                        mid_abs += err;
                        ++n_mid;
                    }
                    const bool is_close = (std::abs(target) <= 12.0) &&
                                          (s.depth_eff >= 10u || (s.flags & S32_ENDGAME_EXACT) != 0u) &&
                                          ((s.flags & S32_IS_LEAF_RESEARCH) == 0u);
                    if (is_close) {
                        close_abs += err;
                        ++n_close;
                    }
                }
                uint64_t p_ok = 0u, p_tot = 0u;
                uint16_t e1[kNumPatterns], e2[kNumPatterns];
                for (size_t i = 0; i < val_pairs.size() && i < 4000u; ++i) {
                    const Sample32& s1 = at_merged(val_pairs[i]);
                    const Sample32& s2 = at_merged(val_pairs[i] + 1ULL);
                    const int ply = std::clamp<int>(static_cast<int>(s1.ply), 0, EvalT::kNumPlies - 1);
                    const int st_id = stage_of(ply);
                    EvalT::extract_indices(s1.P, s1.O, e1);
                    EvalT::extract_indices(s2.P, s2.O, e2);
                    const float* ws = wv.data() + static_cast<size_t>(st_id) * stride;
                    float p1 = ws[C], p2 = ws[C];
                    if constexpr (kHasSurplus) {
                        p1 += ws[C + 1u + static_cast<size_t>(bb::popcount(s1.P))];
                        p2 += ws[C + 1u + static_cast<size_t>(bb::popcount(s2.P))];
                    }
                    for (int p = 0; p < kNumPatterns; ++p) {
                        p1 += ws[raw_to_canon[tbl.w_off[static_cast<size_t>(p)] + e1[p]]];
                        p2 += ws[raw_to_canon[tbl.w_off[static_cast<size_t>(p)] + e2[p]]];
                    }
                    const double sg1 = ((s1.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0 : 1.0;
                    const double sg2 = ((s2.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0 : 1.0;
                    const double dv  = sg1 * static_cast<double>(p1) - sg2 * static_cast<double>(p2);
                    if ((s1.root_q_q8 > s2.root_q_q8 && dv > 0.0) ||
                        (s2.root_q_q8 > s1.root_q_q8 && dv < 0.0)) ++p_ok;
                    ++p_tot;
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

                // 1. Assemble rhs = -(X^T g + L_reg w), diag_H (with exact m_{i,j}^2), and h_arr[i]
                run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                    uint32_t c_ids[kNumPatterns];
                    for (int st = s0; st < s1; ++st) {
                        const float* ws = w_vec.data() + static_cast<size_t>(st) * stride;
                        float* rs       = r_vec.data() + static_cast<size_t>(st) * stride;
                        float* ds       = diag_inv.data() + static_cast<size_t>(st) * stride;
                        std::fill(rs, rs + stride, 0.0f);
                        std::fill(ds, ds + stride, 0.0f);

                        const size_t b0 = stage_off[static_cast<size_t>(st)];
                        const size_t b1 = stage_off[static_cast<size_t>(st + 1)];
                        for (size_t i = b0; i < b1; ++i) {
                            const auto& cs = samples[i];
                            float pred = ws[C];
                            if constexpr (kHasSurplus) pred += ws[C + 1u + cs.disc_p];
                            for (int p = 0; p < kNumPatterns; ++p) {
                                const uint32_t cid = pat_canon_off[static_cast<size_t>(p)] + cs.local_canon[p];
                                c_ids[p] = cid;
                                pred += ws[cid];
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
                                pcg_sample_eval(pred, cs.target, cs.base_weight, cs.is_endgame != 0u, li, gi, hi);
                            }
                            h_arr[i] = hi;
                            for (int p = 0; p < kNumPatterns; ++p) {
                                rs[c_ids[p]] -= gi;
                            }
                            rs[C] -= gi;
                            if constexpr (kHasSurplus) rs[C + 1u + cs.disc_p] -= gi;

                            // Exact multiplicity m_{i,j}^2 for diagonal preconditioner
                            std::sort(c_ids, c_ids + kNumPatterns);
                            for (int k = 0; k < kNumPatterns; ) {
                                const uint32_t id = c_ids[k];
                                int m = 1;
                                while (k + m < kNumPatterns && c_ids[k + m] == id) ++m;
                                ds[id] += hi * static_cast<float>(m * m);
                                k += m;
                            }
                            ds[C] += hi;
                            if constexpr (kHasSurplus) ds[C + 1u + cs.disc_p] += hi;
                        }

                        // Add -L_reg * w to rhs and L_reg diagonal to diag
                        const float* w_m2 = (st >= 2) ? (w_vec.data() + static_cast<size_t>(st - 2) * stride) : nullptr;
                        const float* w_p2 = (st + 2 < n_stages) ? (w_vec.data() + static_cast<size_t>(st + 2) * stride) : nullptr;
                        const float* w_m1 = (st >= 1) ? (w_vec.data() + static_cast<size_t>(st - 1) * stride) : nullptr;
                        const float* w_p1 = (st + 1 < n_stages) ? (w_vec.data() + static_cast<size_t>(st + 1) * stride) : nullptr;
                        const float deg_even = (w_m2 ? 1.0f : 0.0f) + (w_p2 ? 1.0f : 0.0f);
                        const float l_m1     = w_m1 ? lamodd_edge[static_cast<size_t>(st - 1)] : 0.0f;
                        const float l_p1     = w_p1 ? lamodd_edge[static_cast<size_t>(st)] : 0.0f;
                        const float deg_odd  = l_m1 + l_p1;

                        for (size_t j = 0; j < C; ++j) {
                            const float vj = ws[j];
                            float reg_g = lam0_arr[j] * vj;
                            const float le = lameven_arr[j];
                            if (w_m2) reg_g += le * (vj - w_m2[j]);
                            if (w_p2) reg_g += le * (vj - w_p2[j]);
                            if (w_m1) reg_g += l_m1 * (vj - w_m1[j]);
                            if (w_p1) reg_g += l_p1 * (vj - w_p1[j]);
                            rs[j] -= reg_g;

                            const float diag_v = ds[j] + lam0_arr[j] + deg_even * le + deg_odd;
                            ds[j] = 1.0f / std::max(diag_v, 1.0e-3f);
                        }
                        rs[C] -= kBiasL2 * ws[C];
                        ds[C]  = 1.0f / std::max(ds[C] + kBiasL2, 1.0e-3f);
                        if constexpr (kHasSurplus) {
                            const float s_l2 = cfg.pcg_lam0 * 0.25f;
                            const float s_le = cfg.pcg_lameven * 0.5f;
                            for (size_t k = 0; k < S_surp; ++k) {
                                const size_t j = C + 1u + k;
                                const float vj = ws[j];
                                float reg_g = s_l2 * vj;
                                if (w_m2) reg_g += s_le * (vj - w_m2[j]);
                                if (w_p2) reg_g += s_le * (vj - w_p2[j]);
                                if (w_m1) reg_g += l_m1 * (vj - w_m1[j]);
                                if (w_p1) reg_g += l_p1 * (vj - w_p1[j]);
                                rs[j] -= reg_g;
                                const float diag_v = ds[j] + s_l2 + deg_even * s_le + deg_odd;
                                ds[j] = 1.0f / std::max(diag_v, 1.0e-3f);
                            }
                        }
                    }
                });

                // 2. Initialize PCG: dw = 0, z = M^{-1} r, p = z, rz = r^T z
                std::vector<double> t_dot(static_cast<size_t>(n_threads), 0.0);
                run_stage_parallel([&](int tid, int s0, int s1) {
                    double acc = 0.0;
                    const size_t off0 = static_cast<size_t>(s0) * stride;
                    const size_t off1 = static_cast<size_t>(s1) * stride;
                    for (size_t i = off0; i < off1; ++i) {
                        dw_vec[i] = 0.0f;
                        const float zi = diag_inv[i] * r_vec[i];
                        z_vec[i] = zi;
                        p_vec[i] = zi;
                        acc += static_cast<double>(r_vec[i]) * static_cast<double>(zi);
                    }
                    t_dot[static_cast<size_t>(tid)] = acc;
                });
                double rz = 0.0;
                for (double v : t_dot) rz += v;

                // 3. PCG inner iterations
                for (int it = 0; it < n_inner && rz > 1.0e-18; ++it) {
                    // Ap = X^T H X p + L_reg p (lock-free parallel across stages)
                    run_stage_parallel([&](int tid, int s0, int s1) {
                        double pAp_local = 0.0;
                        for (int st = s0; st < s1; ++st) {
                            const float* ps  = p_vec.data() + static_cast<size_t>(st) * stride;
                            float*       aps = Ap_vec.data() + static_cast<size_t>(st) * stride;
                            std::fill(aps, aps + stride, 0.0f);

                            const size_t b0 = stage_off[static_cast<size_t>(st)];
                            const size_t b1 = stage_off[static_cast<size_t>(st + 1)];
                            for (size_t i = b0; i < b1; ++i) {
                                const auto& cs = samples[i];
                                float xp = ps[C];
                                if constexpr (kHasSurplus) xp += ps[C + 1u + cs.disc_p];
                                for (int p = 0; p < kNumPatterns; ++p) {
                                    xp += ps[pat_canon_off[static_cast<size_t>(p)] + cs.local_canon[p]];
                                }
                                const float hxp = h_arr[i] * xp;
                                for (int p = 0; p < kNumPatterns; ++p) {
                                    aps[pat_canon_off[static_cast<size_t>(p)] + cs.local_canon[p]] += hxp;
                                }
                                aps[C] += hxp;
                                if constexpr (kHasSurplus) aps[C + 1u + cs.disc_p] += hxp;
                            }

                            const float* p_m2 = (st >= 2) ? (p_vec.data() + static_cast<size_t>(st - 2) * stride) : nullptr;
                            const float* p_p2 = (st + 2 < n_stages) ? (p_vec.data() + static_cast<size_t>(st + 2) * stride) : nullptr;
                            const float* p_m1 = (st >= 1) ? (p_vec.data() + static_cast<size_t>(st - 1) * stride) : nullptr;
                            const float* p_p1 = (st + 1 < n_stages) ? (p_vec.data() + static_cast<size_t>(st + 1) * stride) : nullptr;
                            const float l_m1  = p_m1 ? lamodd_edge[static_cast<size_t>(st - 1)] : 0.0f;
                            const float l_p1  = p_p1 ? lamodd_edge[static_cast<size_t>(st)] : 0.0f;

                            for (size_t j = 0; j < C; ++j) {
                                const float vj = ps[j];
                                float reg_p = lam0_arr[j] * vj;
                                const float le = lameven_arr[j];
                                if (p_m2) reg_p += le * (vj - p_m2[j]);
                                if (p_p2) reg_p += le * (vj - p_p2[j]);
                                if (p_m1) reg_p += l_m1 * (vj - p_m1[j]);
                                if (p_p1) reg_p += l_p1 * (vj - p_p1[j]);
                                aps[j] += reg_p;
                                pAp_local += static_cast<double>(vj) * static_cast<double>(aps[j]);
                            }
                            aps[C] += kBiasL2 * ps[C];
                            pAp_local += static_cast<double>(ps[C]) * static_cast<double>(aps[C]);
                            if constexpr (kHasSurplus) {
                                const float s_l2 = cfg.pcg_lam0 * 0.25f;
                                const float s_le = cfg.pcg_lameven * 0.5f;
                                for (size_t k = 0; k < S_surp; ++k) {
                                    const size_t j = C + 1u + k;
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
                    if (pAp <= 1.0e-18 || !std::isfinite(pAp)) break;

                    const float alpha = static_cast<float>(rz / pAp);
                    run_stage_parallel([&](int tid, int s0, int s1) {
                        double rz_local = 0.0;
                        const size_t off0 = static_cast<size_t>(s0) * stride;
                        const size_t off1 = static_cast<size_t>(s1) * stride;
                        for (size_t i = off0; i < off1; ++i) {
                            dw_vec[i] += alpha * p_vec[i];
                            const float ri = r_vec[i] - alpha * Ap_vec[i];
                            r_vec[i] = ri;
                            const float zi = diag_inv[i] * ri;
                            z_vec[i] = zi;
                            rz_local += static_cast<double>(ri) * static_cast<double>(zi);
                        }
                        t_dot[static_cast<size_t>(tid)] = rz_local;
                    });
                    double rz_new = 0.0;
                    for (double v : t_dot) rz_new += v;
                    if (rz_new <= 1.0e-18 || !std::isfinite(rz_new)) break;

                    const float beta = static_cast<float>(rz_new / rz);
                    rz = rz_new;
                    run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                        const size_t off0 = static_cast<size_t>(s0) * stride;
                        const size_t off1 = static_cast<size_t>(s1) * stride;
                        for (size_t i = off0; i < off1; ++i) {
                            p_vec[i] = z_vec[i] + beta * p_vec[i];
                        }
                    });
                }

                // 4. Update weights: Outer 1 uses pure-L2 warm-start full step; Outer >= 2 uses strict Huber+WDL backtracking
                if (l2_warmstart) {
                    run_stage_parallel([&](int /*tid*/, int s0, int s1) {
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
                        run_stage_parallel([&](int /*tid*/, int s0, int s1) {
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
                        run_stage_parallel([&](int /*tid*/, int s0, int s1) {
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

            // Expand converged D4-canonical weights back to raw StageFP32 tables (exact D4 symmetry, no smoothing/slope override)
            for (int st = 0; st < n_stages; ++st) {
                const float* ws = w_vec.data() + static_cast<size_t>(st) * stride;
                auto& dst = stages[static_cast<size_t>(st)];
                for (int i = 0; i < kTotalStates; ++i) {
                    dst.w[static_cast<size_t>(i)] = std::clamp(ws[raw_to_canon[static_cast<size_t>(i)]], -31.5f, 31.5f);
                }
                dst.bias = std::clamp(ws[C], -31.5f, 31.5f);
                if constexpr (kHasSurplus) {
                    for (int dp = 0; dp < kSurplusStates; ++dp) {
                        dst.surplus[static_cast<size_t>(dp)] = std::clamp(ws[C + 1u + static_cast<size_t>(dp)], -31.5f, 31.5f);
                    }
                }
            }
            hier_folded = true;
        } else {
        // Reusable sparse gradient accumulators per stage / mid-22 / coarse-6 / global-1
        std::vector<std::vector<float>> acc_w(static_cast<size_t>(n_stages), std::vector<float>(kTotalStates, 0.0f));
        std::vector<std::vector<uint32_t>> cnt_w(static_cast<size_t>(n_stages), std::vector<uint32_t>(kTotalStates, 0u));
        std::vector<std::vector<uint32_t>> touched_w(static_cast<size_t>(n_stages));
        std::vector<std::vector<float>> acc_p(static_cast<size_t>(n_stages), std::vector<float>(P_STATES, 0.0f));
        std::vector<std::vector<uint32_t>> cnt_p(static_cast<size_t>(n_stages), std::vector<uint32_t>(P_STATES, 0u));
        std::vector<std::vector<uint32_t>> touched_p(static_cast<size_t>(n_stages));

        std::vector<std::vector<float>> acc_w_m22, acc_p_m22;
        std::vector<std::vector<uint32_t>> cnt_w_m22, touched_w_m22, cnt_p_m22, touched_p_m22;
        if (is_60) {
            acc_w_m22.assign(EvalT::kDefaultStages, std::vector<float>(kTotalStates, 0.0f));
            cnt_w_m22.assign(EvalT::kDefaultStages, std::vector<uint32_t>(kTotalStates, 0u));
            touched_w_m22.resize(EvalT::kDefaultStages);
            acc_p_m22.assign(EvalT::kDefaultStages, std::vector<float>(P_STATES, 0.0f));
            cnt_p_m22.assign(EvalT::kDefaultStages, std::vector<uint32_t>(P_STATES, 0u));
            touched_p_m22.resize(EvalT::kDefaultStages);
        }

        std::vector<std::vector<float>> acc_w_c6(kNumCoarse, std::vector<float>(kTotalStates, 0.0f));
        std::vector<std::vector<uint32_t>> cnt_w_c6(kNumCoarse, std::vector<uint32_t>(kTotalStates, 0u));
        std::vector<std::vector<uint32_t>> touched_w_c6(kNumCoarse);
        std::vector<std::vector<float>> acc_p_c6(kNumCoarse, std::vector<float>(P_STATES, 0.0f));
        std::vector<std::vector<uint32_t>> cnt_p_c6(kNumCoarse, std::vector<uint32_t>(P_STATES, 0u));
        std::vector<std::vector<uint32_t>> touched_p_c6(kNumCoarse);

        std::vector<float> acc_w_glob(kTotalStates, 0.0f);
        std::vector<uint32_t> cnt_w_glob(kTotalStates, 0u);
        std::vector<uint32_t> touched_w_glob;
        std::vector<float> acc_p_glob(P_STATES, 0.0f);
        std::vector<uint32_t> cnt_p_glob(P_STATES, 0u);
        std::vector<uint32_t> touched_p_glob;

        std::vector<std::array<float, kSurplusStates>>    acc_s(static_cast<size_t>(n_stages));
        std::vector<std::array<uint32_t, kSurplusStates>> cnt_s(static_cast<size_t>(n_stages));
        std::vector<std::array<float, kSurplusStates>>    acc_s_m22(is_60 ? EvalT::kDefaultStages : 0);
        std::vector<std::array<uint32_t, kSurplusStates>> cnt_s_m22(is_60 ? EvalT::kDefaultStages : 0);
        std::vector<std::array<float, kSurplusStates>>    acc_s_c6(kNumCoarse);
        std::vector<std::array<uint32_t, kSurplusStates>> cnt_s_c6(kNumCoarse);
        std::array<float, kSurplusStates>    acc_s_glob{};
        std::array<uint32_t, kSurplusStates> cnt_s_glob{};

        std::vector<uint64_t> porder = train_pairs;
        size_t pair_cursor = 0;
        const size_t total_batches  = static_cast<size_t>(std::max(1, cfg.phase1_epochs)) * batches_per_ep;
        size_t global_batch = 0;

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

                struct GradRec { uint8_t st; uint8_t is_parent; uint32_t off; float g; };
                std::vector<std::vector<GradRec>> t_grads(static_cast<size_t>(n_threads));
                std::vector<std::vector<float>> t_bias(static_cast<size_t>(n_threads), std::vector<float>(static_cast<size_t>(n_stages), 0.0f));
                std::vector<std::vector<uint32_t>> t_bcnt(static_cast<size_t>(n_threads), std::vector<uint32_t>(static_cast<size_t>(n_stages), 0u));

                auto worker = [&](int tid) {
                    const size_t s0 = b0 + (bn * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                    const size_t s1 = b0 + (bn * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                    auto& out = t_grads[static_cast<size_t>(tid)];
                    out.reserve((s1 - s0) * (kNumPatterns + 36u));
                    auto& bg = t_bias[static_cast<size_t>(tid)];
                    auto& bc = t_bcnt[static_cast<size_t>(tid)];
                    std::fill(bg.begin(), bg.end(), 0.0f);
                    std::fill(bc.begin(), bc.end(), 0u);

                    for (size_t i = s0; i < s1; ++i) {
                        const uint64_t gidx = order[i];
                        const Sample32& s = at_merged(gidx);
                        double target_d = 0.0;
                        const float wt = static_cast<float>(sample_weight_and_target(gidx, s, target_d));
                        const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                        const int st_id = stage_of(ply);
                        const int dp = bb::popcount(s.P);
                        uint16_t eff[kNumPatterns];
                        EvalT::extract_indices(s.P, s.O, eff);
                        float g[kNumGroups];
                        const float pred = forward_hpf_linear(st_id, eff, g, dp);
                        const float g_val = wt * loss_grad_scalar(st_id, pred, static_cast<float>(target_d));
                        bg[static_cast<size_t>(st_id)] += g_val;
                        bc[static_cast<size_t>(st_id)] += 1u;
                        if constexpr (kHasSurplus) {
                            out.push_back(GradRec{static_cast<uint8_t>(st_id), 2u, static_cast<uint32_t>(dp), g_val});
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
                };

                if (n_threads == 1) {
                    worker(0);
                } else {
                    std::vector<std::thread> ths;
                    ths.reserve(static_cast<size_t>(n_threads));
                    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker, t);
                    for (auto& th : ths) th.join();
                }

                // PairRank auxiliary gradient on Sample32 pairs (256 pairs per batch)
                if (cfg.pair_weight > 0.0f && !porder.empty()) {
                    const size_t n_pr = std::min<size_t>(256u, porder.size());
                    auto& out0 = t_grads[0];
                    for (size_t k = 0; k < n_pr; ++k) {
                        const uint64_t idx = porder[pair_cursor];
                        pair_cursor = (pair_cursor + 1u) % porder.size();
                        const Sample32& s1 = at_merged(idx);
                        const Sample32& s2 = at_merged(idx + 1ULL);
                        const int ply = std::clamp<int>(static_cast<int>(s1.ply), 0, EvalT::kNumPlies - 1);
                        const int st_id = stage_of(ply);
                        const int dp1 = bb::popcount(s1.P);
                        const int dp2 = bb::popcount(s2.P);
                        uint16_t e1[kNumPatterns], e2[kNumPatterns];
                        EvalT::extract_indices(s1.P, s1.O, e1);
                        EvalT::extract_indices(s2.P, s2.O, e2);
                        float g1[kNumGroups], g2[kNumGroups];
                        const float p1 = forward_hpf_linear(st_id, e1, g1, dp1);
                        const float p2 = forward_hpf_linear(st_id, e2, g2, dp2);
                        // L = log(1 + exp(-y_sign * (sg1*p1 - sg2*p2) * 0.5))
                        const float sg1 = ((s1.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0f : 1.0f;
                        const float sg2 = ((s2.flags & S32_ROOT_SIGN_NEG) != 0u) ? -1.0f : 1.0f;
                        const float y_sign = (s1.root_q_q8 > s2.root_q_q8) ? 1.0f : -1.0f;
                        const float margin = y_sign * (sg1 * p1 - sg2 * p2) * 0.5f;
                        const float prob_err = 1.0f / (1.0f + std::exp(std::clamp(margin, -12.0f, 12.0f)));
                        // dL/dp1 = -0.5 * y_sign * sg1 * prob_err, dL/dp2 = +0.5 * y_sign * sg2 * prob_err
                        const float gp1 = -0.5f * cfg.pair_weight * y_sign * sg1 * prob_err;
                        const float gp2 =  0.5f * cfg.pair_weight * y_sign * sg2 * prob_err;
                        if constexpr (kHasSurplus) {
                            if (dp1 != dp2 || sg1 != sg2) {
                                out0.push_back(GradRec{static_cast<uint8_t>(st_id), 2u, static_cast<uint32_t>(dp1), gp1});
                                out0.push_back(GradRec{static_cast<uint8_t>(st_id), 2u, static_cast<uint32_t>(dp2), gp2});
                            }
                        }
                        for (int p = 0; p < kNumPatterns; ++p) {
                            if (e1[p] == e2[p] && sg1 == sg2) continue;
                            out0.push_back(GradRec{static_cast<uint8_t>(st_id), 0u, tbl.w_off[static_cast<size_t>(p)] + e1[p], gp1});
                            out0.push_back(GradRec{static_cast<uint8_t>(st_id), 0u, tbl.w_off[static_cast<size_t>(p)] + e2[p], gp2});
                            if (pmap.pat_has_p[static_cast<size_t>(p)]) {
                                const uint8_t ptid = pmap.pat_tid[static_cast<size_t>(p)];
                                const uint32_t po1 = pmap.pat_p_off[static_cast<size_t>(p)] + pmap.proj[ptid][e1[p]];
                                const uint32_t po2 = pmap.pat_p_off[static_cast<size_t>(p)] + pmap.proj[ptid][e2[p]];
                                if (po1 != po2 || sg1 != sg2) {
                                    out0.push_back(GradRec{static_cast<uint8_t>(st_id), 1u, po1, gp1});
                                    out0.push_back(GradRec{static_cast<uint8_t>(st_id), 1u, po2, gp2});
                                }
                            }
                        }
                    }
                }

                // Aggregate per-state gradients deterministically, then apply 1 AdamW step per touched state
                for (int st = 0; st < n_stages; ++st) {
                    float gb = 0.0f; uint32_t gc = 0u;
                    for (int t = 0; t < n_threads; ++t) {
                        gb += t_bias[static_cast<size_t>(t)][static_cast<size_t>(st)];
                        gc += t_bcnt[static_cast<size_t>(t)][static_cast<size_t>(st)];
                    }
                    if (gc > 0u) {
                        auto& S = stages[static_cast<size_t>(st)];
                        adamw_update(S.bias, S.bias_m, S.bias_v, S.bias_step, gb / static_cast<float>(gc), lr, 0.0f, 32.0f);
                    }
                    touched_w[static_cast<size_t>(st)].clear();
                    touched_p[static_cast<size_t>(st)].clear();
                }

                if (is_60) {
                    for (int m = 0; m < EvalT::kDefaultStages; ++m) {
                        touched_w_m22[static_cast<size_t>(m)].clear();
                        touched_p_m22[static_cast<size_t>(m)].clear();
                    }
                }
                for (int c = 0; c < kNumCoarse; ++c) {
                    touched_w_c6[static_cast<size_t>(c)].clear();
                    touched_p_c6[static_cast<size_t>(c)].clear();
                }
                touched_w_glob.clear();
                touched_p_glob.clear();

                for (int t = 0; t < n_threads; ++t) {
                    for (const auto& gr : t_grads[static_cast<size_t>(t)]) {
                        const int c6 = coarse_of_st(static_cast<int>(gr.st));
                        const int m22 = mid22_of(static_cast<int>(gr.st));
                        if (gr.is_parent == 0u) {
                            if (cnt_w[gr.st][gr.off] == 0u) touched_w[gr.st].push_back(gr.off);
                            acc_w[gr.st][gr.off] += gr.g;
                            cnt_w[gr.st][gr.off] += 1u;

                            if (is_60) {
                                if (cnt_w_m22[m22][gr.off] == 0u) touched_w_m22[m22].push_back(gr.off);
                                acc_w_m22[m22][gr.off] += gr.g;
                                cnt_w_m22[m22][gr.off] += 1u;
                            }

                            if (cnt_w_c6[c6][gr.off] == 0u) touched_w_c6[c6].push_back(gr.off);
                            acc_w_c6[c6][gr.off] += gr.g;
                            cnt_w_c6[c6][gr.off] += 1u;

                            if (cnt_w_glob[gr.off] == 0u) touched_w_glob.push_back(gr.off);
                            acc_w_glob[gr.off] += gr.g;
                            cnt_w_glob[gr.off] += 1u;
                        } else if (gr.is_parent == 1u) {
                            if (cnt_p[gr.st][gr.off] == 0u) touched_p[gr.st].push_back(gr.off);
                            acc_p[gr.st][gr.off] += gr.g;
                            cnt_p[gr.st][gr.off] += 1u;

                            if (is_60) {
                                if (cnt_p_m22[m22][gr.off] == 0u) touched_p_m22[m22].push_back(gr.off);
                                acc_p_m22[m22][gr.off] += gr.g;
                                cnt_p_m22[m22][gr.off] += 1u;
                            }

                            if (cnt_p_c6[c6][gr.off] == 0u) touched_p_c6[c6].push_back(gr.off);
                            acc_p_c6[c6][gr.off] += gr.g;
                            cnt_p_c6[c6][gr.off] += 1u;

                            if (cnt_p_glob[gr.off] == 0u) touched_p_glob.push_back(gr.off);
                            acc_p_glob[gr.off] += gr.g;
                            cnt_p_glob[gr.off] += 1u;
                        } else if constexpr (kHasSurplus) {
                            acc_s[gr.st][gr.off] += gr.g;
                            cnt_s[gr.st][gr.off] += 1u;
                            if (is_60) {
                                acc_s_m22[m22][gr.off] += gr.g;
                                cnt_s_m22[m22][gr.off] += 1u;
                            }
                            acc_s_c6[c6][gr.off] += gr.g;
                            cnt_s_c6[c6][gr.off] += 1u;
                            acc_s_glob[gr.off] += gr.g;
                            cnt_s_glob[gr.off] += 1u;
                        }
                    }
                }

                for (uint32_t off : touched_w_glob) {
                    const float g_avg = acc_w_glob[off] / static_cast<float>(cnt_w_glob[off]);
                    acc_w_glob[off] = 0.0f;
                    cnt_w_glob[off] = 0u;
                    adamw_update(glob_lvl.w[off], glob_lvl.w_m[off], glob_lvl.w_v[off], glob_lvl.w_step[off], g_avg, lr, cfg.wd_glob, 24.0f);
                }
                for (uint32_t off : touched_p_glob) {
                    const float g_avg = acc_p_glob[off] / static_cast<float>(cnt_p_glob[off]);
                    acc_p_glob[off] = 0.0f;
                    cnt_p_glob[off] = 0u;
                    adamw_update(glob_lvl.pw[off], glob_lvl.pw_m[off], glob_lvl.pw_v[off], glob_lvl.pw_step[off], g_avg, lr, cfg.wd_p_glob, 24.0f);
                }
                for (int c = 0; c < kNumCoarse; ++c) {
                    auto& cl = c6_lvls[static_cast<size_t>(c)];
                    for (uint32_t off : touched_w_c6[static_cast<size_t>(c)]) {
                        const float g_avg = acc_w_c6[static_cast<size_t>(c)][off] / static_cast<float>(cnt_w_c6[static_cast<size_t>(c)][off]);
                        acc_w_c6[static_cast<size_t>(c)][off] = 0.0f;
                        cnt_w_c6[static_cast<size_t>(c)][off] = 0u;
                        adamw_update(cl.w[off], cl.w_m[off], cl.w_v[off], cl.w_step[off], g_avg, lr, cfg.wd_c6, 24.0f);
                    }
                    for (uint32_t off : touched_p_c6[static_cast<size_t>(c)]) {
                        const float g_avg = acc_p_c6[static_cast<size_t>(c)][off] / static_cast<float>(cnt_p_c6[static_cast<size_t>(c)][off]);
                        acc_p_c6[static_cast<size_t>(c)][off] = 0.0f;
                        cnt_p_c6[static_cast<size_t>(c)][off] = 0u;
                        adamw_update(cl.pw[off], cl.pw_m[off], cl.pw_v[off], cl.pw_step[off], g_avg, lr, cfg.wd_p_c6, 24.0f);
                    }
                }
                if (is_60) {
                    for (int m = 0; m < EvalT::kDefaultStages; ++m) {
                        auto& ml = mid22_lvls[static_cast<size_t>(m)];
                        for (uint32_t off : touched_w_m22[static_cast<size_t>(m)]) {
                            const float g_avg = acc_w_m22[static_cast<size_t>(m)][off] / static_cast<float>(cnt_w_m22[static_cast<size_t>(m)][off]);
                            acc_w_m22[static_cast<size_t>(m)][off] = 0.0f;
                            cnt_w_m22[static_cast<size_t>(m)][off] = 0u;
                            adamw_update(ml.w[off], ml.w_m[off], ml.w_v[off], ml.w_step[off], g_avg, lr, cfg.wd_mid22, 24.0f);
                        }
                        for (uint32_t off : touched_p_m22[static_cast<size_t>(m)]) {
                            const float g_avg = acc_p_m22[static_cast<size_t>(m)][off] / static_cast<float>(cnt_p_m22[static_cast<size_t>(m)][off]);
                            acc_p_m22[static_cast<size_t>(m)][off] = 0.0f;
                            cnt_p_m22[static_cast<size_t>(m)][off] = 0u;
                            adamw_update(ml.pw[off], ml.pw_m[off], ml.pw_v[off], ml.pw_step[off], g_avg, lr, cfg.wd_p_mid22, 24.0f);
                        }
                    }
                }
                const float fine_wd   = is_60 ? cfg.wd_fine60   : cfg.l2_reg;
                const float fine_p_wd = is_60 ? cfg.wd_p_fine60 : cfg.parent_l2_reg;
                for (int st = 0; st < n_stages; ++st) {
                    auto& S = stages[static_cast<size_t>(st)];
                    for (uint32_t off : touched_w[static_cast<size_t>(st)]) {
                        const float g_avg = acc_w[static_cast<size_t>(st)][off] / static_cast<float>(cnt_w[static_cast<size_t>(st)][off]);
                        acc_w[static_cast<size_t>(st)][off] = 0.0f;
                        cnt_w[static_cast<size_t>(st)][off] = 0u;
                        adamw_update(S.w[off], S.w_m[off], S.w_v[off], S.w_step[off], g_avg, lr, fine_wd, 24.0f);
                    }
                    for (uint32_t off : touched_p[static_cast<size_t>(st)]) {
                        const float g_avg = acc_p[static_cast<size_t>(st)][off] / static_cast<float>(cnt_p[static_cast<size_t>(st)][off]);
                        acc_p[static_cast<size_t>(st)][off] = 0.0f;
                        cnt_p[static_cast<size_t>(st)][off] = 0u;
                        adamw_update(S.pw[off], S.pw_m[off], S.pw_v[off], S.pw_step[off], g_avg, lr, fine_p_wd, 24.0f);
                    }
                    if constexpr (kHasSurplus) {
                        for (size_t dp = 0; dp < kSurplusStates; ++dp) {
                            const uint32_t sc = cnt_s[static_cast<size_t>(st)][dp];
                            if (sc == 0u) continue;
                            const float g_avg = acc_s[static_cast<size_t>(st)][dp] / static_cast<float>(sc);
                            acc_s[static_cast<size_t>(st)][dp] = 0.0f;
                            cnt_s[static_cast<size_t>(st)][dp] = 0u;
                            adamw_update(S.surplus[dp], S.surplus_m[dp], S.surplus_v[dp], S.surplus_step[dp], g_avg, lr, fine_wd, 24.0f);
                        }
                    }
                }
                if constexpr (kHasSurplus) {
                    for (size_t dp = 0; dp < kSurplusStates; ++dp) {
                        const uint32_t sc = cnt_s_glob[dp];
                        if (sc == 0u) continue;
                        const float g_avg = acc_s_glob[dp] / static_cast<float>(sc);
                        acc_s_glob[dp] = 0.0f;
                        cnt_s_glob[dp] = 0u;
                        adamw_update(glob_lvl.surplus[dp], glob_lvl.surplus_m[dp], glob_lvl.surplus_v[dp], glob_lvl.surplus_step[dp], g_avg, lr, cfg.wd_glob, 24.0f);
                    }
                    for (int c = 0; c < kNumCoarse; ++c) {
                        auto& cl = c6_lvls[static_cast<size_t>(c)];
                        for (size_t dp = 0; dp < kSurplusStates; ++dp) {
                            const uint32_t sc = cnt_s_c6[static_cast<size_t>(c)][dp];
                            if (sc == 0u) continue;
                            const float g_avg = acc_s_c6[static_cast<size_t>(c)][dp] / static_cast<float>(sc);
                            acc_s_c6[static_cast<size_t>(c)][dp] = 0.0f;
                            cnt_s_c6[static_cast<size_t>(c)][dp] = 0u;
                            adamw_update(cl.surplus[dp], cl.surplus_m[dp], cl.surplus_v[dp], cl.surplus_step[dp], g_avg, lr, cfg.wd_c6, 24.0f);
                        }
                    }
                    if (is_60) {
                        for (int m = 0; m < EvalT::kDefaultStages; ++m) {
                            auto& ml = mid22_lvls[static_cast<size_t>(m)];
                            for (size_t dp = 0; dp < kSurplusStates; ++dp) {
                                const uint32_t sc = cnt_s_m22[static_cast<size_t>(m)][dp];
                                if (sc == 0u) continue;
                                const float g_avg = acc_s_m22[static_cast<size_t>(m)][dp] / static_cast<float>(sc);
                                acc_s_m22[static_cast<size_t>(m)][dp] = 0.0f;
                                cnt_s_m22[static_cast<size_t>(m)][dp] = 0u;
                                adamw_update(ml.surplus[dp], ml.surplus_m[dp], ml.surplus_v[dp], ml.surplus_step[dp], g_avg, lr, cfg.wd_mid22, 24.0f);
                            }
                        }
                    }
                }
            }

            // Same-parity adjacent stage smoothing on both parent and child residual tables
            const float alpha_adj = is_60
                ? ((ep + 1 < cfg.phase1_epochs) ? 0.08f : 0.03f)
                : ((ep + 1 < cfg.phase1_epochs) ? 0.06f : 0.02f);
            std::vector<std::vector<float>> prev_w(static_cast<size_t>(n_stages)), prev_p(static_cast<size_t>(n_stages));
            std::vector<std::array<float, kSurplusStates>> prev_s(static_cast<size_t>(n_stages));
            for (int st = 0; st < n_stages; ++st) {
                prev_w[static_cast<size_t>(st)] = stages[static_cast<size_t>(st)].w;
                prev_p[static_cast<size_t>(st)] = stages[static_cast<size_t>(st)].pw;
                if constexpr (kHasSurplus) prev_s[static_cast<size_t>(st)] = stages[static_cast<size_t>(st)].surplus;
            }
            for (int st = 0; st < n_stages; ++st) {
                const bool has_lo = (st >= 2), has_hi = (st + 2 < n_stages);
                if (!has_lo && !has_hi) continue;
                const float inv_c = (has_lo && has_hi) ? 0.5f : 1.0f;
                auto& dw = stages[static_cast<size_t>(st)].w;
                for (int i = 0; i < kTotalStates; ++i) {
                    float nb = 0.0f;
                    if (has_lo) nb += prev_w[static_cast<size_t>(st - 2)][static_cast<size_t>(i)];
                    if (has_hi) nb += prev_w[static_cast<size_t>(st + 2)][static_cast<size_t>(i)];
                    dw[static_cast<size_t>(i)] = (1.0f - alpha_adj) * prev_w[static_cast<size_t>(st)][static_cast<size_t>(i)] + alpha_adj * (nb * inv_c);
                }
                auto& dp = stages[static_cast<size_t>(st)].pw;
                for (uint32_t i = 0; i < P_STATES; ++i) {
                    float nb = 0.0f;
                    if (has_lo) nb += prev_p[static_cast<size_t>(st - 2)][i];
                    if (has_hi) nb += prev_p[static_cast<size_t>(st + 2)][i];
                    dp[i] = (1.0f - alpha_adj) * prev_p[static_cast<size_t>(st)][i] + alpha_adj * (nb * inv_c);
                }
                if constexpr (kHasSurplus) {
                    auto& ds = stages[static_cast<size_t>(st)].surplus;
                    for (size_t i = 0; i < kSurplusStates; ++i) {
                        float nb = 0.0f;
                        if (has_lo) nb += prev_s[static_cast<size_t>(st - 2)][i];
                        if (has_hi) nb += prev_s[static_cast<size_t>(st + 2)][i];
                        ds[i] = (1.0f - alpha_adj) * prev_s[static_cast<size_t>(st)][i] + alpha_adj * (nb * inv_c);
                    }
                }
            }
            if (is_60) {
                const float alpha_m22 = (ep + 1 < cfg.phase1_epochs) ? 0.06f : 0.02f;
                std::vector<std::vector<float>> pm_w(EvalT::kDefaultStages), pm_p(EvalT::kDefaultStages);
                std::vector<std::array<float, kSurplusStates>> pm_s(EvalT::kDefaultStages);
                for (int m = 0; m < EvalT::kDefaultStages; ++m) {
                    pm_w[static_cast<size_t>(m)] = mid22_lvls[static_cast<size_t>(m)].w;
                    pm_p[static_cast<size_t>(m)] = mid22_lvls[static_cast<size_t>(m)].pw;
                    if constexpr (kHasSurplus) pm_s[static_cast<size_t>(m)] = mid22_lvls[static_cast<size_t>(m)].surplus;
                }
                for (int m = 0; m < EvalT::kDefaultStages; ++m) {
                    const bool has_lo = (m >= 2), has_hi = (m + 2 < EvalT::kDefaultStages);
                    if (!has_lo && !has_hi) continue;
                    const float inv_c = (has_lo && has_hi) ? 0.5f : 1.0f;
                    auto& dw = mid22_lvls[static_cast<size_t>(m)].w;
                    for (int i = 0; i < kTotalStates; ++i) {
                        float nb = 0.0f;
                        if (has_lo) nb += pm_w[static_cast<size_t>(m - 2)][static_cast<size_t>(i)];
                        if (has_hi) nb += pm_w[static_cast<size_t>(m + 2)][static_cast<size_t>(i)];
                        dw[static_cast<size_t>(i)] = (1.0f - alpha_m22) * pm_w[static_cast<size_t>(m)][static_cast<size_t>(i)] + alpha_m22 * (nb * inv_c);
                    }
                    auto& dp = mid22_lvls[static_cast<size_t>(m)].pw;
                    for (uint32_t i = 0; i < P_STATES; ++i) {
                        float nb = 0.0f;
                        if (has_lo) nb += pm_p[static_cast<size_t>(m - 2)][i];
                        if (has_hi) nb += pm_p[static_cast<size_t>(m + 2)][i];
                        dp[i] = (1.0f - alpha_m22) * pm_p[static_cast<size_t>(m)][i] + alpha_m22 * (nb * inv_c);
                    }
                    if constexpr (kHasSurplus) {
                        auto& ds = mid22_lvls[static_cast<size_t>(m)].surplus;
                        for (size_t i = 0; i < kSurplusStates; ++i) {
                            float nb = 0.0f;
                            if (has_lo) nb += pm_s[static_cast<size_t>(m - 2)][i];
                            if (has_hi) nb += pm_s[static_cast<size_t>(m + 2)][i];
                            ds[i] = (1.0f - alpha_m22) * pm_s[static_cast<size_t>(m)][i] + alpha_m22 * (nb * inv_c);
                        }
                    }
                }
            }
        }

        // Merge Global-1 + Coarse-6 (+ Mid-22) + Fine + P2-HPF parent weights into child tables (zero inference overhead!)
        for (int st = 0; st < n_stages; ++st) {
            auto& S = stages[static_cast<size_t>(st)];
            const int c6 = coarse_of_st(st);
            const auto& cl = c6_lvls[static_cast<size_t>(c6)];
            const int m22 = mid22_of(st);
            for (int i = 0; i < kTotalStates; ++i) {
                float sum_w = S.w[static_cast<size_t>(i)] + glob_lvl.w[static_cast<size_t>(i)] + cl.w[static_cast<size_t>(i)];
                if (is_60) sum_w += mid22_lvls[static_cast<size_t>(m22)].w[static_cast<size_t>(i)];
                S.w[static_cast<size_t>(i)] = std::clamp(sum_w, -31.5f, 31.5f);
            }
            for (int tid = 0; tid < kNumTypes; ++tid) {
                if (!pmap.type_has_p[static_cast<size_t>(tid)]) continue;
                const auto& ts = tbl.types[static_cast<size_t>(tid)];
                const uint32_t poff = pmap.type_p_off[static_cast<size_t>(tid)];
                const auto& pr = pmap.proj[static_cast<size_t>(tid)];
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
            std::fill(S.pw.begin(), S.pw.end(), 0.0f);
        }
        std::fill(glob_lvl.w.begin(), glob_lvl.w.end(), 0.0f);
        std::fill(glob_lvl.pw.begin(), glob_lvl.pw.end(), 0.0f);
        glob_lvl.surplus.fill(0.0f);
        for (int c = 0; c < kNumCoarse; ++c) {
            std::fill(c6_lvls[static_cast<size_t>(c)].w.begin(), c6_lvls[static_cast<size_t>(c)].w.end(), 0.0f);
            std::fill(c6_lvls[static_cast<size_t>(c)].pw.begin(), c6_lvls[static_cast<size_t>(c)].pw.end(), 0.0f);
            c6_lvls[static_cast<size_t>(c)].surplus.fill(0.0f);
        }
        if (is_60) {
            for (int m = 0; m < EvalT::kDefaultStages; ++m) {
                std::fill(mid22_lvls[static_cast<size_t>(m)].w.begin(), mid22_lvls[static_cast<size_t>(m)].w.end(), 0.0f);
                std::fill(mid22_lvls[static_cast<size_t>(m)].pw.begin(), mid22_lvls[static_cast<size_t>(m)].pw.end(), 0.0f);
                mid22_lvls[static_cast<size_t>(m)].surplus.fill(0.0f);
            }
        }
        hier_folded = true;

        // D4 symmetrize merged FP32 weights
        {
            uint32_t pow3_arr[11];
            pow3_arr[0] = 1;
            for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;
            for (int tid = 0; tid < kNumTypes; ++tid) {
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
                for (int st = 0; st < n_stages; ++st) {
                    float* wp = stages[static_cast<size_t>(st)].w.data() + ts.w_offset;
                    std::fill(w_sum.begin(), w_sum.end(), 0.0);
                    std::fill(w_cnt.begin(), w_cnt.end(), 0u);
                    for (uint32_t s = 0; s < sc; ++s) { w_sum[canon[s]] += wp[s]; w_cnt[canon[s]] += 1u; }
                    for (uint32_t s = 0; s < sc; ++s) wp[s] = static_cast<float>(w_sum[canon[s]] / w_cnt[canon[s]]);
                }
            }
        }

        // Per-stage unit-slope & bias recalibration on validation set
        {
            struct SlStat { double sy=0, sp=0, spp=0, syp=0, n=0; };
            std::vector<SlStat> ss(static_cast<size_t>(n_stages));
            for (uint64_t idx : val_idx) {
                const Sample32& s = at_merged(idx);
                double y = 0.0;
                (void)EoFmTrainer::compute_sample_weight_and_target(s, y);
                const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                const int st_id = stage_of(ply);
                uint16_t eff[kNumPatterns];
                EvalT::extract_indices(s.P, s.O, eff);
                float g[kNumGroups];
                const double p = static_cast<double>(forward_hpf_linear(st_id, eff, g, bb::popcount(s.P)));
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
                st.bias = static_cast<float>(st.bias * slope + shift);
            }
        }
        } // end if (cfg.use_pcg) / else (AdamW)

        std::vector<double> p1_st_mae(static_cast<size_t>(n_stages), 0.0);
        rep.phase1_val = evaluate_val(false, &p1_st_mae);

        // ---------------------------------------------------------------------
        // Phase 2a: L1 Spatial-Group Nonlinear Head (8 -> 4 SCReLU -> 1)
        //           Zero-initialized W2 residual; AdamW; enabled per-stage only if Val MAE improves
        // ---------------------------------------------------------------------
        if (cfg.train_nl_head && cfg.phase2_epochs > 0) {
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
                            double target_d = 0.0;
                            const float wt = static_cast<float>(sample_weight_and_target(gidx, s, target_d));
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

                    if (n_threads == 1) {
                        worker(0);
                    } else {
                        std::vector<std::thread> ths;
                        ths.reserve(static_cast<size_t>(n_threads));
                        for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker, t);
                        for (auto& th : ths) th.join();
                    }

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

        // ---------------------------------------------------------------------
        // Phase 2b: Split uint8_t Heteroscedastic Uncertainty (var) on Val/OOF
        // ---------------------------------------------------------------------
        std::vector<std::vector<uint32_t>> var_cnt(static_cast<size_t>(n_stages), std::vector<uint32_t>(kVarStates, 0u));
        if (cfg.train_sigma && cfg.sigma_epochs > 0) {
            std::vector<uint64_t> sig_order = val_idx;
            for (int ep = 0; ep < cfg.sigma_epochs; ++ep) {
                std::shuffle(sig_order.begin(), sig_order.end(), rng_);
                for (uint64_t idx : sig_order) {
                    const Sample32& s = at_merged(idx);
                    double target_d = 0.0;
                    (void)EoFmTrainer::compute_sample_weight_and_target(s, target_d);
                    const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                    const int st_id = stage_of(ply);
                    uint16_t eff[kNumPatterns];
                    EvalT::extract_indices(s.P, s.O, eff);
                    auto& st = stages[static_cast<size_t>(st_id)];
                    float g[kNumGroups];
                    float pred = forward_hpf_linear(st_id, eff, g, bb::popcount(s.P));
                    if (st.nl_enabled) {
                        float a[kNlHidden], sv[kNlHidden];
                        pred += forward_nl(st, g, a, sv);
                    }
                    const float err = pred - static_cast<float>(target_d);
                    const float target_var = std::min(err * err, 36.0f);

                    float pred_var = 0.0f;
                    for (int i = 0; i < kVarInsts; ++i) {
                        const uint8_t p = tbl.var_pat_idx[static_cast<size_t>(i)];
                        const uint32_t vo = tbl.var_off[static_cast<size_t>(i)] + eff[p];
                        pred_var += st.var[vo];
                        if (ep == 0) var_cnt[static_cast<size_t>(st_id)][vo] += 1u;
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
                const Sample32& s = at_merged(idx);
                double target_d = 0.0;
                (void)EoFmTrainer::compute_sample_weight_and_target(s, target_d);
                const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                const int st_id = stage_of(ply);
                uint16_t eff[kNumPatterns];
                EvalT::extract_indices(s.P, s.O, eff);
                const auto& st = stages[static_cast<size_t>(st_id)];
                float g[kNumGroups];
                float pred = forward_hpf_linear(st_id, eff, g, bb::popcount(s.P));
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
        auto qw = std::make_shared<typename EvalT::Weights>(n_stages);
        uint64_t var_zero_cnt = 0;
        const uint64_t var_tot_cnt = static_cast<uint64_t>(n_stages) * static_cast<uint64_t>(kVarStates);
        for (int st_id = 0; st_id < n_stages; ++st_id) {
            const auto& src = stages[static_cast<size_t>(st_id)];
            auto& dst       = qw->stages[static_cast<size_t>(st_id)];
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
            double sum_wv = 0.0;
            uint64_t sum_c = 0;
            for (int i = 0; i < kVarStates; ++i) {
                const uint32_t vc = var_cnt[static_cast<size_t>(st_id)][static_cast<size_t>(i)];
                if (vc > 0u) {
                    sum_wv += static_cast<double>(vc) * static_cast<double>(src.var[static_cast<size_t>(i)]);
                    sum_c  += vc;
                }
            }
            const double v_stage = (sum_c > 0) ? (sum_wv / static_cast<double>(sum_c)) : (16.0 / 32.0);
            uint8_t* dst_var = qw->var_ptr(st_id);
            for (int i = 0; i < kVarStates; ++i) {
                const double n = static_cast<double>(var_cnt[static_cast<size_t>(st_id)][static_cast<size_t>(i)]);
                const double v_eb  = (n * static_cast<double>(src.var[static_cast<size_t>(i)]) + 16.0 * v_stage) / (n + 16.0);
                const double v_exp = v_eb * (1.0 + 0.35 * (8.0 / (n + 8.0)));
                const long vq = std::lround(v_exp * EvalT::kVarScaleQ6);
                dst_var[i] = static_cast<uint8_t>(std::clamp<long>(vq, 1L, 255L));
                if (dst_var[i] == 0u) ++var_zero_cnt;
            }
        }
        qw->symmetrize();
        std::printf("P2CoreExport: var==0 count=%llu / %llu (%.2f%%)\n",
                    static_cast<unsigned long long>(var_zero_cnt),
                    static_cast<unsigned long long>(var_tot_cnt),
                    100.0 * static_cast<double>(var_zero_cnt) / static_cast<double>(var_tot_cnt));

        // Quantization RMS audit on val subset
        EvalT qeval(qw, true, true);
        double q_sq = 0.0;
        const size_t q_n = std::min<size_t>(val_idx.size(), 4096u);
        for (size_t i = 0; i < q_n; ++i) {
            const Sample32& s = at_merged(val_idx[i]);
            const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
            const int st_id = stage_of(ply);
            uint16_t eff[kNumPatterns];
            EvalT::extract_indices(s.P, s.O, eff);
            float g[kNumGroups];
            float fp = forward_hpf_linear(st_id, eff, g, bb::popcount(s.P));
            if (stages[static_cast<size_t>(st_id)].nl_enabled) {
                float a[kNlHidden], sv[kNlHidden];
                fp += forward_nl(stages[static_cast<size_t>(st_id)], g, a, sv);
            }
            fp = std::clamp(fp, -64.0f, 64.0f);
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

using P2CoreTrainer   = P2CoreTrainerT<p2c::eval::P2CoreEval>;
using P2CoreV2Trainer = P2CoreTrainerT<p2c::eval::P2CoreV2Eval>;

} // namespace p2c::train
