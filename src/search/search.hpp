#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/hash.hpp"
#include "core/types.hpp"
#include "eval/endgame_mo.hpp"
#include "eval/midgame_mo.hpp"
#include "eval/eval_interface.hpp"
#include "search/endgame.hpp"
#include "search/mpc.hpp"
#include "search/tt.hpp"

namespace p2c::search {

#ifndef P2C_MID_SKIP_POT_MOB
#define P2C_MID_SKIP_POT_MOB 1
#endif
#ifndef P2C_MID_FAST_D4
#define P2C_MID_FAST_D4 0
#endif
#ifndef P2C_MID_ETC_NO_PROBE
#define P2C_MID_ETC_NO_PROBE 0
#endif

struct SearchConfig {
    int     max_depth              = 60;
    int     endgame_exact_empties  = 14;
    int     endgame_wld_empties    = 0;     // 0 = disabled (exact WLD proof up to this empties count)
    int     endgame_mpc_empties    = 0;     // 0 = disabled (legacy behavior)
    float   endgame_mpc_t          = 1.85f; // Selective endgame MPC sigma multiplier
    int     endgame_mpc_leaf_exact = 14;    // Exact leaf handoff inside selective endgame
    int     time_limit_ms          = 0;     // 0 = unlimited (Hard Deadline)
    int     soft_time_limit_ms     = 0;     // 0 = disabled (Soft Deadline for natural ID stop)
    int     num_threads            = 1;     // 1 = self-play; 4 = Lazy SMP
    bool    mpc_enabled            = false;
    bool    mpc_dyn_t              = true;
    float   mpc_t_base             = 1.55f;
    uint8_t mpc_level              = 1;
    bool    multi_stage_mpc        = false; // E2-1: multi-stage selectivity (lvl 4 -> 3 -> 2)
    bool    static_mpc             = false; // E2-1: d=2 -> d_shallow=0 static ProbCut
    bool    use_local_tt           = true;  // Thread-local endgame TT (enabled by default)
    bool    fast_gate              = false; // E1-3B: fused 24-pattern Fast Gate lazy eval at !is_pv depth<=0
    float   fast_gate_mult         = 2.5f;  // E1-3B: Fast Gate sigma multiplier
    bool    fast_move_order        = false; // E1-3B: use 24-pat / eg_mo in non-PV d=4..6 / eg move ordering
    bool    midgame_lmr_v2         = false; // Progressive midgame LMR (red 1..3)
    int     remaining_game_ms      = 0;     // E5-B: remaining total game clock ms (0 = infer from soft/hard)
    bool    endgame_ladder         = false; // E5-B: 6-stage endgame selectivity ladder (73->87->95->98->99->100%)
    bool    disable_lmr            = true;  // E10-A: midgame LMR disabled by default (audit flag)
    bool    mpc_no_recursive       = false; // E5-B: audit flag to disable recursive MPC (probe_mpc_lvl = 0)
    bool    mid_mpc_recursive      = false; // E9-B: midgame recursive MPC disabled by default (endgame recursive stays ON)
    int     d1_skip_moves_empties  = 20;    // E18-A: skip d=1 child get_moves when empties-1 >= threshold
    bool    d2_tt_probe            = true;  // E18-A: gate d=2 NWS TT probe
    float   static_mpc_d2_t_offset = 0.35f; // E18-A: d=2 static MPC selectivity offset over mpc_t_base
    bool    mid_mpc_d3             = true;  // E18-B: enable d==3 -> ds=1 midgame MPC
    int     mo_1ply_top_k          = 5;     // E18-B: top-K moves for non-PV 1-ply MO (PV = K+1, 0 = all)
    int     etc_min_depth          = 6;     // E18-B: minimum depth for midgame ETC
    int     eg_1ply_min_empties    = 22;    // E22-B: min empties for non-PV selective-EG 1-ply EGMO3
    int     eg_1ply_top_k          = 4;     // E22-B: top-K moves for selective-EG 1-ply EGMO3
    // E22-C: SPSA-externalized search & time-management parameters (zero-diff defaults)
    float   eg_k_scale             = 0.0f;  // EG-MPC sigma multiplier offset: sigma_mult = 1 + eg_k_scale
    float   mpc_dyn_t_slope        = 0.05f; // Dynamic-t slope below 24 empties
    float   mid_mpc_d3_t_offset    = 0.15f; // d==3 midgame MPC t offset
    float   static_mpc_d8_t_offset = 1.15f; // d>=8 static MPC t offset
    float   mid_mpc_gate_k         = 0.55f; // Midgame MPC non-whiff pre-gate k
    float   eg_mpc_gate_k          = 1.00f; // Endgame MPC non-whiff pre-gate k
    float   rec_var_w_eg           = 0.15f; // Recursive MPC inner variance weight (endgame)
    float   eg_child_t_offset      = 0.45f; // Recursive endgame MPC child_t offset
    float   tm_w_open              = 0.90f; // Game-clock weight for empties >= 45
    float   tm_w_mid_late          = 1.55f; // Game-clock weight for empties 27..30
    float   tm_w_eg_21_24          = 2.00f; // Game-clock scale anchor for empties 21..24
    float   tm_hard_mult           = 1.00f; // Hard-deadline multiplier scale
    float   tm_pred_2ply_coef      = 0.85f; // Predictive 2-ply soft-stop coefficient
    float   eg_borrow_scale        = 1.00f; // Exact-borrow remaining-ms threshold scale
    float   eg_ladder_kappa_scale  = 1.00f; // Endgame ladder next-stage kappa scale
    bool    use_corr_hist          = false; // E24: 4-table Multi-Correction History
    float   corr_hist_scale        = 1.00f; // E24: Correction History amplitude scale [0.0, 2.0]
    bool    mpc_tt_store           = false; // Store MPC cutoff bounds into TT with mpc_lvl tag
    bool    use_ua_mpc             = false; // E26: Uncertainty-Aware dynamic MPC scaling
    float   ua_mpc_strength        = 1.00f; // E26: UA-MPC log-variance strength [0.0, 2.0]
    bool    eg_wld_first           = false; // E37-A: WLD-first progressive selectivity + bounded margin decider for 23..28e
    bool    cut_asym_mpc           = false; // E37-B: Stockfish-style cut-node asymmetric midgame MPC
    float   cut_mpc_t_delta        = 0.12f; // E37-B: Asymmetric MPC t delta [0.0, 0.50]
    bool    mid_iir                = false; // E37-C: Internal Iterative Reductions on PV/Cut-node without TT move (midgame)
    int     iir_min_depth          = 6;     // E37-C: Min depth for IIR [4, 12]
    bool    mid_multicut           = false; // E37-C: Midgame Cut-node parity-preserving Multi-Cut (M, C, R=2)
    int     multicut_m             = 6;     // E37-C: Max candidate moves probed in Multi-Cut [2, 12]
    int     multicut_c             = 3;     // E37-C: Cutoff count threshold in Multi-Cut [2, 6]
    int     tm_eg_reserve_ms       = 0;     // E43-B: Protected <=22e endgame clock vault in ms (0 = legacy 0-bit compat)
    float   eg_wld_23_24_kappa     = 1.80f; // E43-B: Endgame ladder kappa for lvl=2 -> WLD at 23..24e (1.80 = legacy)
    float   cmh_scale              = 0.0f;  // E43-B: 2D Countermove-History ordering scale [0.0, 2.0] (0.0 = disabled)
};

struct SearchResult {
    int      best_move       = MOVE_NONE;
    int      score           = 0;     // [-SCORE_MAX, +SCORE_MAX] (1 disc = 128)
    int      completed_depth = 0;
    uint64_t nodes           = 0;
    bool     exact_endgame   = false;
};

struct DcrLeafInfo {
    uint64_t P         = 0;
    uint64_t O         = 0;
    int      ply       = 0;
    int      root_sign = 1; // +1: leaf stm == root stm, -1: opposite
    bool     valid     = false;
};

struct DcrSearchResult {
    int         best_move       = MOVE_NONE;
    int         best_score      = 0;
    int         completed_depth = 0;
    uint64_t    nodes           = 0;
    bool        exact_endgame   = false;
    bool        has_pv1_leaf    = false;
    DcrLeafInfo pv1_leaf{};
    bool        has_pv2         = false;
    int         pv2_move        = MOVE_NONE;
    int         pv2_score       = 0;
    DcrLeafInfo pv2_leaf{};
};

struct TreeStrapNode {
    uint64_t P            = 0;
    uint64_t O            = 0;
    int16_t  search_score = 0;
    uint8_t  ply          = 0;
    uint8_t  search_depth = 0;
    uint8_t  flags        = 0;
};

enum : uint8_t {
    kLadderStageExact = 0,
    kLadderStageWld   = 250
};

// E13-C: Estimate exact-solvable empties reachable within 15% of remaining game time
// calibrated for 20+ MNPS endgame speed (bf=2.00), clamped to [16, 24].
// rem=3000ms -> sd=22, rem=1000ms -> sd=20, rem=500ms -> sd=19.
inline int estimate_solvable_depth(int remaining_ms) noexcept {
    const double budget_ms = static_cast<double>(std::max(1, remaining_ms)) * 0.15;
    double acc_ms = 0.0;
    double p = std::pow(2.0, 15);
    int sd = 16;
    for (int k = 15; k <= 24; ++k) {
        acc_ms += p / 20000.0;
        if (acc_ms <= budget_ms) {
            sd = std::max(sd, k);
        } else {
            break;
        }
        p *= 2.0;
    }
    return std::clamp(sd, 16, 24);
}

// E13-C / E22-C: Recalibrated exact-solvability check using 50% time-borrowing budget.
inline bool can_borrow_exact(int empties, int rem_ms, float borrow_scale = 1.0f) noexcept {
    const double sc = (borrow_scale != 1.0f)
        ? std::clamp(static_cast<double>(borrow_scale), 0.25, 4.0)
        : 1.0;
    const auto thr = [sc](int base_ms) noexcept -> int {
        return (sc == 1.0)
            ? base_ms
            : std::max(1, static_cast<int>(std::lround(static_cast<double>(base_ms) * sc)));
    };
    if (empties <= 17) return true;
    if (empties == 18) return rem_ms >= thr(25);
    if (empties == 19) return rem_ms >= thr(120);
    if (empties == 20) return rem_ms >= thr(150);
    if (empties == 21) return rem_ms >= thr(220);
    if (empties == 22) return rem_ms >= thr(520);
    return false;
}

// E23-A: Empties-aware exact-solve borrowing budget (reclaims unused 17..18e clock without overrun).
inline double exact_borrow_budget_ms(int empties, int rem_ms, double hard_cap) noexcept {
    const double r = static_cast<double>(std::max(1, rem_ms));
    double frac = 0.52;
    double keep = 80.0;
    if (empties <= 18)      { frac = 0.85; keep = 20.0; }
    else if (empties == 19) { frac = 0.75; keep = 35.0; }
    else if (empties == 20) { frac = 0.60; keep = 65.0; }
    else if (empties == 21) { frac = 0.58; keep = 70.0; }
    const double cap = std::min(r * frac, std::max(1.0, r - keep));
    return std::max(hard_cap, cap);
}

// E34-D: Endgame selectivity ladder (<=17 Exact, 18..19 {5,Exact}, 20..22 WLD/Exact,
//        23..24 {5,3,2,WLD}, 25..26 {5,4,3}, >=27 {5,4}).
inline std::vector<uint8_t> build_eg_ladder_stages(int empties, bool has_eg_mpc, int rem_ms = 1000) {
    if (!has_eg_mpc || empties <= 17) return {kLadderStageExact};
    if (empties <= 19) return {5, kLadderStageExact};
    if (empties == 20) {
        return (rem_ms >= 150)
            ? std::vector<uint8_t>{5, kLadderStageExact}
            : std::vector<uint8_t>{5, 3, kLadderStageExact};
    }
    if (empties == 21) {
        return (rem_ms >= 220)
            ? std::vector<uint8_t>{5, 3, kLadderStageExact}
            : std::vector<uint8_t>{5, 3, kLadderStageWld};
    }
    if (empties == 22) {
        return (rem_ms >= 520)
            ? std::vector<uint8_t>{5, 3, kLadderStageWld, kLadderStageExact}
            : std::vector<uint8_t>{5, 3, 2, kLadderStageWld};
    }
    if (empties <= 24) return {5, 3, 2, kLadderStageWld};
    if (empties <= 26) return {5, 4, 3};
    return {5, 4};
}

// E43-B: Endgame clock vault floor helper
inline int eg_reserve_floor_ms(int empties, int usable_ms, int eg_res_ms) noexcept {
    if (eg_res_ms <= 0 || empties < 23 || usable_ms <= 10) return 0;
    const int vault_22 = std::min(eg_res_ms, usable_ms / 2);
    if (empties >= 25) {
        return std::min(std::max(0, usable_ms - 5), vault_22 + (eg_res_ms / 3));
    }
    return vault_22;
}

// E16-C2 / E22-C: Odd-boundary symmetric game-clock allocator (Black & White w_sum = 22.45 exact match).
inline void compute_move_time_budget(int remaining_ms, int empties,
                                     int& out_soft_ms, int& out_hard_ms,
                                     const SearchConfig* tm_cfg = nullptr) noexcept {
    const int emp_c   = std::clamp(empties, 1, 60);
    const int rem     = std::max(5, remaining_ms);
    const int reserve = std::min(15, std::max(0, rem / 32));
    const int usable  = std::max(5, rem - reserve);

    if (emp_c <= 16) {
        const int max_s = (emp_c <= 12) ? 30 : 65;
        const int soft  = std::clamp(std::min(static_cast<int>(std::lround(usable * 0.35)), max_s), 5, usable);
        const int hard  = std::clamp(std::min(static_cast<int>(std::lround(usable * 0.65)), soft * 3), soft, usable);
        out_soft_ms = soft;
        out_hard_ms = hard;
        return;
    }

    const double w_open     = (tm_cfg != nullptr && tm_cfg->tm_w_open != 0.90f)
        ? static_cast<double>(tm_cfg->tm_w_open) : 0.90;
    const double w_mid_late = (tm_cfg != nullptr && tm_cfg->tm_w_mid_late != 1.55f)
        ? static_cast<double>(tm_cfg->tm_w_mid_late) : 1.55;
    const double eg_scale   = (tm_cfg != nullptr && tm_cfg->tm_w_eg_21_24 != 2.00f)
        ? (static_cast<double>(tm_cfg->tm_w_eg_21_24) / 2.0) : 1.0;
    const double hard_scale = (tm_cfg != nullptr && tm_cfg->tm_hard_mult != 1.00f)
        ? static_cast<double>(tm_cfg->tm_hard_mult) : 1.0;

    auto weight_for = [&](int e) noexcept -> double {
        const bool odd = ((e & 1) != 0);
        if (e >= 51) return w_open * 1.35;                  // Cold-TT opening boost (52e, 51e only)
        if (e >= 45) return w_open;                         // Early opening (50..45e)
        if (e >= 31) return 1.25;                           // Midgame (44..31e)
        if (e >= 27) return w_mid_late;                     // Late midgame / 27..28e deep ladder
        if (e >= 25) return odd ? 1.25 : 1.35;              // 25..26e deep ladder
        if (e >= 23) return 1.85 * eg_scale;                // (24,23)
        if (e >= 21) return (odd ? 1.85 : 1.95) * eg_scale; // (22,21)
        if (e >= 19) return odd ? 0.40 : 0.80;              // Protects 19e/20e exact solve
        return odd ? 0.05 : 0.12;                           // 17e/18e exact reserve
    };

    const int eg_res_ms = (tm_cfg != nullptr && tm_cfg->tm_eg_reserve_ms > 0) ? tm_cfg->tm_eg_reserve_ms : 0;
    if (eg_res_ms > 0 && emp_c >= 23) {
        const int vault_22 = std::min(eg_res_ms, usable / 2);
        const int floor_e  = eg_reserve_floor_ms(emp_c, usable, eg_res_ms);
        const int pool     = std::max(5, usable - vault_22);
        double w_sum_mid = 0.05;
        for (int e = emp_c; e >= 23; e -= 2) w_sum_mid += weight_for(e);
        const double raw_soft = static_cast<double>(pool) * (weight_for(emp_c) / w_sum_mid);
        const int soft_cap = std::max(5, static_cast<int>(static_cast<double>(pool) * 0.45));
        const int soft = std::clamp(static_cast<int>(std::lround(raw_soft)), 5, soft_cap);
        const double hard_mult = 2.0 * hard_scale;
        const double hard_frac = (emp_c >= 25) ? 0.45 : 0.50;
        int hard_cap = std::max(soft, static_cast<int>(static_cast<double>(pool) * hard_frac));
        hard_cap = std::min(hard_cap, std::max(soft, usable - floor_e));
        const int hard = std::clamp(static_cast<int>(std::lround(static_cast<double>(soft) * hard_mult)), soft, hard_cap);
        out_soft_ms = soft;
        out_hard_ms = hard;
        return;
    }

    double w_sum = 0.05;
    for (int e = emp_c; e >= 17; e -= 2) {
        w_sum += weight_for(e);
    }

    const double raw_soft  = static_cast<double>(usable) * (weight_for(emp_c) / w_sum);
    const double soft_frac = (emp_c >= 23)
        ? 0.45
        : ((emp_c == 22) ? 0.50 : ((emp_c == 21) ? 0.54 : 0.68));
    const int soft_cap     = std::max(5, static_cast<int>(static_cast<double>(usable) * soft_frac));
    const int soft         = std::clamp(static_cast<int>(std::lround(raw_soft)), 5, soft_cap);

    const double hard_mult = ((emp_c <= 22) ? 2.4 : 2.0) * hard_scale;
    const double hard_frac = (emp_c >= 25)
        ? 0.45
        : ((emp_c == 24 || emp_c == 23)
               ? 0.50
               : ((emp_c == 22) ? 0.58 : ((emp_c == 21) ? 0.64 : 0.76)));
    int hard_cap = std::max(soft, static_cast<int>(static_cast<double>(usable) * hard_frac));
    // Phase E33-B / E34-C: Tail safety floor at 20..22e to prevent 17..19e exact-solve starvation
    if (emp_c == 20 && usable > 65) {
        hard_cap = std::min(hard_cap, std::max(soft, usable - 45));
    } else if (emp_c == 21 && usable > 95) {
        hard_cap = std::min(hard_cap, std::max(soft, usable - 65));
    } else if (emp_c == 22 && usable > 120) {
        hard_cap = std::min(hard_cap, std::max(soft, usable - 80));
    }
    const int hard = std::clamp(static_cast<int>(std::lround(static_cast<double>(soft) * hard_mult)), soft, hard_cap);

    out_soft_ms = soft;
    out_hard_ms = hard;
}

// E22-C: Apply a single key=value parameter to SearchConfig with safety clamping.
inline bool apply_search_param_kv(SearchConfig& cfg, const std::string& key, double val) noexcept {
    if (!std::isfinite(val)) return false;
    if (key == "mpc_t_base")             { cfg.mpc_t_base             = static_cast<float>(std::clamp(val, 0.50, 2.20)); return true; }
    if (key == "eg_k_scale")             { cfg.eg_k_scale             = static_cast<float>(std::clamp(val, -0.35, 0.50)); return true; }
    if (key == "mpc_dyn_t_slope")        { cfg.mpc_dyn_t_slope        = static_cast<float>(std::clamp(val, 0.00, 0.12)); return true; }
    if (key == "static_mpc_d2_t_offset") { cfg.static_mpc_d2_t_offset = static_cast<float>(std::clamp(val, 0.00, 1.00)); return true; }
    if (key == "mid_mpc_d3_t_offset")    { cfg.mid_mpc_d3_t_offset    = static_cast<float>(std::clamp(val, -0.20, 0.60)); return true; }
    if (key == "static_mpc_d8_t_offset") { cfg.static_mpc_d8_t_offset = static_cast<float>(std::clamp(val, 0.50, 2.00)); return true; }
    if (key == "mid_mpc_gate_k")         { cfg.mid_mpc_gate_k         = static_cast<float>(std::clamp(val, 0.10, 1.50)); return true; }
    if (key == "eg_mpc_gate_k")          { cfg.eg_mpc_gate_k          = static_cast<float>(std::clamp(val, 0.30, 2.00)); return true; }
    if (key == "rec_var_w_eg")           { cfg.rec_var_w_eg           = static_cast<float>(std::clamp(val, 0.00, 0.60)); return true; }
    if (key == "eg_child_t_offset")      { cfg.eg_child_t_offset      = static_cast<float>(std::clamp(val, 0.00, 1.20)); return true; }
    if (key == "mo_1ply_top_k")          { cfg.mo_1ply_top_k          = std::clamp(static_cast<int>(std::lround(val)), 0, 16); return true; }
    if (key == "etc_min_depth")          { cfg.etc_min_depth          = std::clamp(static_cast<int>(std::lround(val)), 3, 12); return true; }
    if (key == "d1_skip_moves_empties")  { cfg.d1_skip_moves_empties  = std::clamp(static_cast<int>(std::lround(val)), 12, 60); return true; }
    if (key == "tm_w_open")              { cfg.tm_w_open              = static_cast<float>(std::clamp(val, 0.40, 1.60)); return true; }
    if (key == "tm_w_mid_late")          { cfg.tm_w_mid_late          = static_cast<float>(std::clamp(val, 0.80, 2.50)); return true; }
    if (key == "tm_w_eg_21_24")          { cfg.tm_w_eg_21_24          = static_cast<float>(std::clamp(val, 1.00, 3.20)); return true; }
    if (key == "tm_hard_mult")           { cfg.tm_hard_mult           = static_cast<float>(std::clamp(val, 0.65, 1.50)); return true; }
    if (key == "tm_pred_2ply_coef")      { cfg.tm_pred_2ply_coef      = static_cast<float>(std::clamp(val, 0.45, 1.35)); return true; }
    if (key == "eg_borrow_scale")        { cfg.eg_borrow_scale        = static_cast<float>(std::clamp(val, 0.50, 2.00)); return true; }
    if (key == "eg_ladder_kappa_scale")  { cfg.eg_ladder_kappa_scale  = static_cast<float>(std::clamp(val, 0.50, 1.80)); return true; }
    if (key == "endgame_mpc_leaf_exact") { cfg.endgame_mpc_leaf_exact = std::clamp(static_cast<int>(std::lround(val)), 10, 18); return true; }
    if (key == "eg_1ply_min_empties")    { cfg.eg_1ply_min_empties    = std::clamp(static_cast<int>(std::lround(val)), 16, 30); return true; }
    if (key == "eg_1ply_top_k")          { cfg.eg_1ply_top_k          = std::clamp(static_cast<int>(std::lround(val)), 0, 16); return true; }
    if (key == "corr_hist_scale")        { cfg.corr_hist_scale        = static_cast<float>(std::clamp(val, 0.00, 2.00)); return true; }
    if (key == "ua_mpc_strength")        { cfg.ua_mpc_strength        = static_cast<float>(std::clamp(val, 0.00, 2.00)); return true; }
    if (key == "fast_gate_mult")         { cfg.fast_gate_mult         = static_cast<float>(std::clamp(val, 0.25, 3.50)); return true; }
    if (key == "eg_wld_first")           { cfg.eg_wld_first           = (val >= 0.5); return true; }
    if (key == "cut_asym_mpc")           { cfg.cut_asym_mpc           = (val >= 0.5); return true; }
    if (key == "cut_mpc_t_delta")        { cfg.cut_mpc_t_delta        = static_cast<float>(std::clamp(val, 0.00, 0.50)); return true; }
    if (key == "mid_iir")                { cfg.mid_iir                = (val >= 0.5); return true; }
    if (key == "iir_min_depth")          { cfg.iir_min_depth          = std::clamp(static_cast<int>(std::lround(val)), 4, 12); return true; }
    if (key == "mid_multicut")           { cfg.mid_multicut           = (val >= 0.5); return true; }
    if (key == "multicut_m")             { cfg.multicut_m             = std::clamp(static_cast<int>(std::lround(val)), 2, 12); return true; }
    if (key == "multicut_c")             { cfg.multicut_c             = std::clamp(static_cast<int>(std::lround(val)), 2, 6); return true; }
    if (key == "tm_eg_reserve_ms")       { cfg.tm_eg_reserve_ms       = std::clamp(static_cast<int>(std::lround(val)), 0, 800); return true; }
    if (key == "eg_wld_23_24_kappa")     { cfg.eg_wld_23_24_kappa     = static_cast<float>(std::clamp(val, 1.00, 6.00)); return true; }
    if (key == "cmh_scale")              { cfg.cmh_scale              = static_cast<float>(std::clamp(val, 0.00, 2.00)); return true; }
    if (key == "d2_tt_probe")            { cfg.d2_tt_probe            = (val >= 0.5); return true; }
    return false;
}

inline bool get_search_param_kv(const SearchConfig& cfg, const std::string& key, double& out_val) noexcept {
    if (key == "mpc_t_base")             { out_val = static_cast<double>(cfg.mpc_t_base); return true; }
    if (key == "eg_k_scale")             { out_val = static_cast<double>(cfg.eg_k_scale); return true; }
    if (key == "mpc_dyn_t_slope")        { out_val = static_cast<double>(cfg.mpc_dyn_t_slope); return true; }
    if (key == "static_mpc_d2_t_offset") { out_val = static_cast<double>(cfg.static_mpc_d2_t_offset); return true; }
    if (key == "mid_mpc_d3_t_offset")    { out_val = static_cast<double>(cfg.mid_mpc_d3_t_offset); return true; }
    if (key == "static_mpc_d8_t_offset") { out_val = static_cast<double>(cfg.static_mpc_d8_t_offset); return true; }
    if (key == "mid_mpc_gate_k")         { out_val = static_cast<double>(cfg.mid_mpc_gate_k); return true; }
    if (key == "eg_mpc_gate_k")          { out_val = static_cast<double>(cfg.eg_mpc_gate_k); return true; }
    if (key == "rec_var_w_eg")           { out_val = static_cast<double>(cfg.rec_var_w_eg); return true; }
    if (key == "eg_child_t_offset")      { out_val = static_cast<double>(cfg.eg_child_t_offset); return true; }
    if (key == "mo_1ply_top_k")          { out_val = static_cast<double>(cfg.mo_1ply_top_k); return true; }
    if (key == "etc_min_depth")          { out_val = static_cast<double>(cfg.etc_min_depth); return true; }
    if (key == "d1_skip_moves_empties")  { out_val = static_cast<double>(cfg.d1_skip_moves_empties); return true; }
    if (key == "tm_w_open")              { out_val = static_cast<double>(cfg.tm_w_open); return true; }
    if (key == "tm_w_mid_late")          { out_val = static_cast<double>(cfg.tm_w_mid_late); return true; }
    if (key == "tm_w_eg_21_24")          { out_val = static_cast<double>(cfg.tm_w_eg_21_24); return true; }
    if (key == "tm_hard_mult")           { out_val = static_cast<double>(cfg.tm_hard_mult); return true; }
    if (key == "tm_pred_2ply_coef")      { out_val = static_cast<double>(cfg.tm_pred_2ply_coef); return true; }
    if (key == "eg_borrow_scale")        { out_val = static_cast<double>(cfg.eg_borrow_scale); return true; }
    if (key == "eg_ladder_kappa_scale")  { out_val = static_cast<double>(cfg.eg_ladder_kappa_scale); return true; }
    if (key == "endgame_mpc_leaf_exact") { out_val = static_cast<double>(cfg.endgame_mpc_leaf_exact); return true; }
    if (key == "eg_1ply_min_empties")    { out_val = static_cast<double>(cfg.eg_1ply_min_empties); return true; }
    if (key == "eg_1ply_top_k")          { out_val = static_cast<double>(cfg.eg_1ply_top_k); return true; }
    if (key == "corr_hist_scale")        { out_val = static_cast<double>(cfg.corr_hist_scale); return true; }
    if (key == "ua_mpc_strength")        { out_val = static_cast<double>(cfg.ua_mpc_strength); return true; }
    if (key == "fast_gate_mult")         { out_val = static_cast<double>(cfg.fast_gate_mult); return true; }
    if (key == "eg_wld_first")           { out_val = cfg.eg_wld_first ? 1.0 : 0.0; return true; }
    if (key == "cut_asym_mpc")           { out_val = cfg.cut_asym_mpc ? 1.0 : 0.0; return true; }
    if (key == "cut_mpc_t_delta")        { out_val = static_cast<double>(cfg.cut_mpc_t_delta); return true; }
    if (key == "mid_iir")                { out_val = cfg.mid_iir ? 1.0 : 0.0; return true; }
    if (key == "iir_min_depth")          { out_val = static_cast<double>(cfg.iir_min_depth); return true; }
    if (key == "mid_multicut")           { out_val = cfg.mid_multicut ? 1.0 : 0.0; return true; }
    if (key == "multicut_m")             { out_val = static_cast<double>(cfg.multicut_m); return true; }
    if (key == "multicut_c")             { out_val = static_cast<double>(cfg.multicut_c); return true; }
    if (key == "tm_eg_reserve_ms")       { out_val = static_cast<double>(cfg.tm_eg_reserve_ms); return true; }
    if (key == "eg_wld_23_24_kappa")     { out_val = static_cast<double>(cfg.eg_wld_23_24_kappa); return true; }
    if (key == "cmh_scale")              { out_val = static_cast<double>(cfg.cmh_scale); return true; }
    if (key == "d2_tt_probe")            { out_val = cfg.d2_tt_probe ? 1.0 : 0.0; return true; }
    return false;
}

inline bool load_search_params_file(const std::string& path, SearchConfig& cfg,
                                    std::vector<std::string>* out_keys = nullptr) {
    if (path.empty()) return false;
    std::ifstream ifs(path);
    if (!ifs) return false;
    auto trim = [](std::string s) -> std::string {
        size_t b = 0;
        while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
        size_t e = s.size();
        while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
        return s.substr(b, e - b);
    };
    std::string line;
    int line_no = 0;
    while (std::getline(ifs, line)) {
        ++line_no;
        const size_t hash_pos = line.find('#');
        if (hash_pos != std::string::npos) line.erase(hash_pos);
        line = trim(line);
        if (line.empty()) continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) {
            std::fprintf(stderr, "Error: invalid line %d in params file '%s': missing '='\n",
                         line_no, path.c_str());
            return false;
        }
        const std::string key = trim(line.substr(0, eq));
        const std::string vstr = trim(line.substr(eq + 1));
        if (key.empty() || vstr.empty()) {
            std::fprintf(stderr, "Error: invalid line %d in params file '%s'\n", line_no, path.c_str());
            return false;
        }
        char* endp = nullptr;
        const double val = std::strtod(vstr.c_str(), &endp);
        if (endp == vstr.c_str() || *endp != '\0' || !std::isfinite(val)) {
            std::fprintf(stderr, "Error: invalid float '%s' for key '%s' in '%s'\n",
                         vstr.c_str(), key.c_str(), path.c_str());
            return false;
        }
        if (!apply_search_param_kv(cfg, key, val)) {
            std::fprintf(stderr, "Error: unknown search param key '%s' in '%s'\n",
                         key.c_str(), path.c_str());
            return false;
        }
        if (out_keys != nullptr) out_keys->push_back(key);
    }
    return true;
}

inline bool save_search_params_file(const std::string& path,
                                    const std::vector<std::pair<std::string, double>>& kvs,
                                    const std::string& header_comment = "") {
    if (path.empty()) return false;
    std::ofstream ofs(path, std::ios::trunc);
    if (!ofs) return false;
    if (!header_comment.empty()) {
        size_t pos = 0;
        while (pos < header_comment.size()) {
            const size_t nl = header_comment.find('\n', pos);
            const std::string seg = (nl == std::string::npos)
                ? header_comment.substr(pos)
                : header_comment.substr(pos, nl - pos);
            if (!seg.empty() && seg[0] == '#') {
                ofs << seg << '\n';
            } else {
                ofs << "# " << seg << '\n';
            }
            if (nl == std::string::npos) break;
            pos = nl + 1;
        }
    }
    char buf[64];
    for (const auto& kv : kvs) {
        std::snprintf(buf, sizeof(buf), "%.6f", kv.second);
        ofs << kv.first << "=" << buf << '\n';
    }
    return static_cast<bool>(ofs);
}

struct TreeStrapCollector {
    static constexpr size_t kDedupSlots = 4096u;
    int      min_depth    = 4;
    size_t   max_per_move = 64;
    uint64_t seen_in_move = 0;
    uint64_t rng_state    = 0x72EE572A9ULL;
    uint64_t root_key     = 0;
    uint32_t dedup_epoch  = 1;
    std::vector<TreeStrapNode> samples;
    std::array<uint64_t, kDedupSlots> dedup_keys{};
    std::array<uint32_t, kDedupSlots> dedup_stamps{};

    void clear_move() noexcept {
        samples.clear();
        seen_in_move = 0;
        root_key = 0;
    }

    void reset_move(uint64_t rkey) noexcept {
        samples.clear();
        seen_in_move = 0;
        root_key = rkey;
        if (++dedup_epoch == 0u) {
            dedup_stamps.fill(0u);
            dedup_epoch = 1u;
        }
    }

    uint64_t next_rng() noexcept {
        uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    void record(uint64_t key, uint64_t P, uint64_t O, int best, int a0, int b0,
                int ply, int depth) noexcept {
        if (max_per_move == 0 || key == root_key) return;
        const size_t slot = static_cast<size_t>(key) & (kDedupSlots - 1u);
        if (dedup_stamps[slot] == dedup_epoch && dedup_keys[slot] == key) return;
        dedup_stamps[slot] = dedup_epoch;
        dedup_keys[slot]   = key;

        uint8_t flags = FLAG_TREESTRAP_NODE;
        if (best > a0 && best < b0) {
            flags |= static_cast<uint8_t>(FLAG_BOUND_LOWER | FLAG_BOUND_UPPER);
        } else if (best >= b0) {
            flags |= FLAG_BOUND_LOWER;
        } else {
            flags |= FLAG_BOUND_UPPER;
        }

        const TreeStrapNode node{
            P,
            O,
            static_cast<int16_t>(std::clamp(best, -SCORE_MAX, SCORE_MAX)),
            static_cast<uint8_t>(std::clamp(ply, 0, 60)),
            static_cast<uint8_t>(std::clamp(depth, 0, 63)),
            flags
        };

        ++seen_in_move;
        if (samples.size() < max_per_move) {
            samples.push_back(node);
        } else {
            // Prioritize deeper internal nodes so shallow min_depth leaves don't crowd the reservoir
            size_t min_idx = 0;
            for (size_t i = 1; i < samples.size(); ++i) {
                if (samples[i].search_depth < samples[min_idx].search_depth) {
                    min_idx = i;
                }
            }
            if (node.search_depth > samples[min_idx].search_depth) {
                samples[min_idx] = node;
            } else {
                const uint64_t j = next_rng() % seen_in_move;
                if (j < max_per_move && samples[static_cast<size_t>(j)].search_depth <= node.search_depth) {
                    samples[static_cast<size_t>(j)] = node;
                }
            }
        }
    }
};

struct FastGateLeafSample {
    uint8_t  stage        = 0;
    uint8_t  in_mpc_probe = 0; // 0 = NORMAL_NW, 1 = MPC_PROBE
    uint8_t  empties      = 0;
    uint8_t  pad          = 0;
    int16_t  alpha        = 0;
    int16_t  y_s1         = 0;
    int16_t  y_g2         = 0;
    int16_t  y_full       = 0;
    uint16_t sigma_q      = 0;
};

struct FastGateTraceCollector {
    size_t   max_samples = 65536;
    uint64_t stride_mask = 7ULL;
    uint64_t seen        = 0;
    std::vector<FastGateLeafSample> samples;

    template <typename Eval>
    void record_leaf(uint8_t stage, uint8_t in_mpc_probe, uint8_t empties, int alpha,
                     int16_t y_s1, int16_t y_g2, int16_t y_full, uint16_t sigma_q) noexcept {
        (void)sizeof(Eval);
        if (samples.size() >= max_samples) return;
        const uint64_t s = seen++;
        if ((s & stride_mask) != 0ULL) return;
        samples.push_back(FastGateLeafSample{
            stage, in_mpc_probe, empties, 0,
            static_cast<int16_t>(std::clamp(alpha, -SCORE_MAX, SCORE_MAX)),
            y_s1, y_g2, y_full, sigma_q
        });
    }
};

namespace detail {

// Static square priority table for B4_HYBRID move ordering (higher = better)
constexpr std::array<int, 64> STATIC_SQ_BONUS = {
    120, -24,  24,   8,   8,  24, -24, 120,
    -24, -48,  -8,  -4,  -4,  -8, -48, -24,
     24,  -8,  16,   4,   4,  16,  -8,  24,
      8,  -4,   4,   0,   0,   4,  -4,   8,
      8,  -4,   4,   0,   0,   4,  -4,   8,
     24,  -8,  16,   4,   4,  16,  -8,  24,
    -24, -48,  -8,  -4,  -4,  -8, -48, -24,
    120, -24,  24,   8,   8,  24, -24, 120
};

struct alignas(64) CorrectionHistory {
    static constexpr int      kTableSize     = 2048;
    static constexpr int      kTableMask     = kTableSize - 1;
    static constexpr int      kLimit         = 1024; // 256 = 1.0 disc -> max +/-4.0 discs per entry
    static constexpr int      kMaxCorr       = 384;  // clamp total correction to +/-3.0 discs (+/-384 units)
    static constexpr uint64_t kCorner2x2Mask = 0xC3C300000000C3C3ULL;
    static constexpr uint64_t kEdgeMask      = 0xFF818181818181FFULL;
    static constexpr uint64_t kCenter4x4Mask = 0x00003C3C3C3C0000ULL;

    int16_t corner_cx_[2][kTableSize]{};
    int16_t edge_[2][kTableSize]{};
    int16_t center_[2][kTableSize]{};
    int16_t cont_[2][8][65]{};

    void clear() noexcept {
        std::memset(corner_cx_, 0, sizeof(corner_cx_));
        std::memset(edge_,      0, sizeof(edge_));
        std::memset(center_,    0, sizeof(center_));
        std::memset(cont_,      0, sizeof(cont_));
    }

    static inline int hash_region(uint64_t P, uint64_t O, uint64_t mask,
                                  uint64_t st_mix, uint64_t k1, uint64_t k2) noexcept {
        uint64_t h = ((P & mask) * k1) ^ ((O & mask) * k2) ^ (st_mix * 0x9E3779B97F4A7C15ULL);
        h ^= (h >> 33);
        h *= 0xFF51AFD7ED558CCDULL;
        return static_cast<int>((h >> 53) & static_cast<uint64_t>(kTableMask));
    }

    inline int probe_q8(uint64_t P, uint64_t O, int ply, int empties,
                        uint8_t prev_sq, int32_t scale_q8 = 256) const noexcept {
        const int par = empties & 1;
        const int st8 = std::clamp(ply >> 3, 0, 7);
        const int psq = (prev_sq < 64) ? static_cast<int>(prev_sq) : 64;
        const int ic  = hash_region(P, O, kCorner2x2Mask, static_cast<uint64_t>(st8),
                                    0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL);
        const int ie  = hash_region(P, O, kEdgeMask,      static_cast<uint64_t>(st8),
                                    0x94D049BB133111EBULL, 0xD1B54A32D192ED03ULL);
        const int im  = hash_region(P, O, kCenter4x4Mask, 0ULL,
                                    0xC2B2AE3D27D4EB4FULL, 0x165667B19E3779F9ULL);
        // Weight sum = 36 + 40 + 28 + 24 = 128; / 256 converts grain-256 -> SCORE_UNIT (128 = 1 disc)
        const int32_t raw = 36 * static_cast<int32_t>(corner_cx_[par][ic])
                          + 40 * static_cast<int32_t>(edge_[par][ie])
                          + 28 * static_cast<int32_t>(center_[par][im])
                          + 24 * static_cast<int32_t>(cont_[par][st8][psq]);
        int corr = 0;
        if (scale_q8 == 256) {
            corr = raw / 256;
        } else {
            const int64_t prod = static_cast<int64_t>(raw) * static_cast<int64_t>(scale_q8);
            corr = static_cast<int>((prod >= 0 ? (prod + 32768LL) : (prod - 32768LL)) / 65536LL);
        }
        return std::clamp(corr, -kMaxCorr, kMaxCorr);
    }

    inline int probe(uint64_t P, uint64_t O, int ply, int empties,
                     uint8_t prev_sq, float scale = 1.0f) const noexcept {
        const int32_t sq8 = static_cast<int32_t>(std::lround(static_cast<double>(scale) * 256.0));
        return probe_q8(P, O, ply, empties, prev_sq, sq8);
    }

    static inline void apply_gravity(int16_t& entry, int bonus) noexcept {
        const int cur  = static_cast<int>(entry);
        const int next = cur + bonus - (cur * std::abs(bonus)) / kLimit;
        entry = static_cast<int16_t>(std::clamp(next, -kLimit, kLimit));
    }

    inline void update(uint64_t P, uint64_t O, int ply, int empties,
                       uint8_t prev_sq, int depth, int diff_units) noexcept {
        const int d_clamped = std::clamp(depth, 1, 10);
        const int bonus = std::clamp((diff_units * d_clamped) / 64, -kLimit / 4, kLimit / 4);
        if (bonus == 0) return;
        const int par = empties & 1;
        const int st8 = std::clamp(ply >> 3, 0, 7);
        const int psq = (prev_sq < 64) ? static_cast<int>(prev_sq) : 64;
        const int ic  = hash_region(P, O, kCorner2x2Mask, static_cast<uint64_t>(st8),
                                    0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL);
        const int ie  = hash_region(P, O, kEdgeMask,      static_cast<uint64_t>(st8),
                                    0x94D049BB133111EBULL, 0xD1B54A32D192ED03ULL);
        const int im  = hash_region(P, O, kCenter4x4Mask, 0ULL,
                                    0xC2B2AE3D27D4EB4FULL, 0x165667B19E3779F9ULL);
        apply_gravity(corner_cx_[par][ic], bonus);
        apply_gravity(edge_[par][ie],      bonus);
        apply_gravity(center_[par][im],    bonus);
        apply_gravity(cont_[par][st8][psq], bonus);
    }
};

struct ThreadState {
    int tid = 0;
    uint64_t nodes = 0;
    AbortGuard abort{};
    TreeStrapCollector* ts_collector = nullptr;
    FastGateTraceCollector* fg_collector = nullptr;
    LocalEndgameTT* local_tt = nullptr;
    CorrectionHistory* corr_hist = nullptr;
    int32_t corr_scale_q8 = 256;
    const void* fg_mpc_cached = nullptr;
    float fg_mult_cached = -1.0f;
    std::array<int, 6> fg_margins{1600, 1600, 1600, 1600, 1600, 1600};
    std::array<std::array<uint8_t, 2>, 64> killers{};
    std::array<std::array<int, 64>, 2> history{};
    std::array<std::array<uint8_t, 64>, 2> countermoves{};
    std::array<std::array<std::array<int16_t, 64>, 64>, 2> cmh{};

    static constexpr int kMaxScratchDepth = 96;
    struct OrderedMove {
        uint64_t fl;
        uint64_t c_moves;
        uint64_t key;
        int      order_score;
        uint8_t  sq;
        uint8_t  pad[3];
    };
    static_assert(sizeof(OrderedMove) == 32, "OrderedMove must be 32 bytes");
    struct alignas(64) PlyScratch {
        OrderedMove list[MAX_MOVES];
        eval::EndgameMoEval::MoState3 child_mo3[MAX_MOVES];
        int16_t etc_bonus[MAX_MOVES];
        int16_t base_arr[MAX_MOVES];
        uint8_t idx_arr[MAX_MOVES];
        uint8_t ord[MAX_MOVES];
        uint64_t sort_key[MAX_MOVES];
    };
    std::unique_ptr<PlyScratch[]> scratch_pool;
    std::vector<std::unique_ptr<PlyScratch>> extra_scratch;
    int scratch_depth = 0;

    [[gnu::noinline]]
    PlyScratch& ensure_scratch_slow(int sd) {
        if (!scratch_pool) {
            scratch_pool = std::make_unique<PlyScratch[]>(kMaxScratchDepth);
        }
        if (sd < kMaxScratchDepth) return scratch_pool[sd];
        const size_t extra_idx = static_cast<size_t>(sd - kMaxScratchDepth);
        while (extra_scratch.size() <= extra_idx) {
            extra_scratch.push_back(std::make_unique<PlyScratch>());
        }
        return *extra_scratch[extra_idx];
    }

    __attribute__((always_inline))
    inline PlyScratch& ensure_scratch(int sd) {
        if (__builtin_expect(scratch_pool && sd < kMaxScratchDepth, 1)) {
            return scratch_pool[sd];
        }
        return ensure_scratch_slow(sd);
    }

    void clear_heuristics() noexcept {
        for (auto& k : killers) k = {MOVE_NONE, MOVE_NONE};
        for (auto& h : history) h.fill(0);
        for (auto& cm : countermoves) cm.fill(MOVE_NONE);
        for (auto& side : cmh) for (auto& row : side) row.fill(0);
    }

    void update_cmh(int ply, uint8_t prev_sq, uint8_t sq, int depth, bool is_cutoff = true) noexcept {
        if (prev_sq >= 64 || sq >= 64) return;
        int16_t& h = cmh[ply & 1][prev_sq][sq];
        const int bonus = std::clamp(depth * 6, 6, 64);
        const int delta = is_cutoff ? bonus : -bonus;
        const int cur = static_cast<int>(h);
        h = static_cast<int16_t>(std::clamp(cur + delta - (cur * std::abs(delta)) / 128, -128, 128));
    }

    void update_killer(int ply, uint8_t sq) noexcept {
        if (ply < 0 || ply >= 64 || sq >= 64) return;
        if (killers[ply][0] != sq) {
            killers[ply][1] = killers[ply][0];
            killers[ply][0] = sq;
        }
    }

    void update_history(int ply, uint8_t sq, int depth, bool is_cutoff = true) noexcept {
        if (sq >= 64) return;
        int& h = history[ply & 1][sq];
        const int bonus = std::clamp(depth * 4, 4, 48);
        const int delta = is_cutoff ? bonus : -bonus;
        h = std::clamp(h + delta - (h * std::abs(delta)) / 96, -96, 96);
    }

    void update_countermove(int ply, uint8_t prev_sq, uint8_t sq) noexcept {
        if (prev_sq < 64 && sq < 64) {
            countermoves[ply & 1][prev_sq] = sq;
        }
    }
};

// SFINAE trait for zero-unmake NEON register-diff evaluation (FusedNTupleEval / EoFmEval)
template <typename T, typename = void>
struct has_reg_diff : std::false_type {};
template <typename T>
struct has_reg_diff<T, std::void_t<decltype(T::kHasRegDiff)>>
    : std::bool_constant<T::kHasRegDiff> {};
template <typename T>
inline constexpr bool has_reg_diff_v = has_reg_diff<T>::value;

// SFINAE trait: whether evaluator needs legal move bitboard at d=1 leaves
template <typename T, typename = void>
struct needs_leaf_moves : std::true_type {};
template <typename T>
struct needs_leaf_moves<T, std::void_t<decltype(T::kNeedsLeafMoves)>>
    : std::bool_constant<T::kNeedsLeafMoves> {};
template <typename T>
inline constexpr bool needs_leaf_moves_v = needs_leaf_moves<T>::value;

// SFINAE trait: whether evaluator supports direct d=2 -> d=1 state chaining
template <typename T, typename = void>
struct has_d2_to_d1 : std::false_type {};
template <typename T>
struct has_d2_to_d1<T, std::void_t<decltype(T::kHasD2ToD1)>>
    : std::bool_constant<T::kHasD2ToD1> {};
template <typename T>
inline constexpr bool has_d2_to_d1_v = has_d2_to_d1<T>::value;

// SFINAE trait for 2-stage Sigma-Adaptive Cascade FastGate (EoFmEval)
template <typename T, typename = void>
struct has_cascade_fg : std::false_type {};
template <typename T>
struct has_cascade_fg<T, std::void_t<decltype(T::kHasCascadeFastGate)>>
    : std::bool_constant<T::kHasCascadeFastGate> {};
template <typename T>
inline constexpr bool has_cascade_fg_v = has_cascade_fg<T>::value;

// SFINAE trait for 7Q/8Q pure-linear MO delta evaluation
template <typename T, typename = void>
struct has_mo_delta : std::false_type {};
template <typename T>
struct has_mo_delta<T, std::void_t<decltype(T::kHasMoDelta)>>
    : std::bool_constant<T::kHasMoDelta> {};
template <typename T>
inline constexpr bool has_mo_delta_v = has_mo_delta<T>::value;

// SFINAE trait for score-only evaluation without loading VarStageTable
template <typename T, typename = void>
struct has_eval_score_only : std::false_type {};
template <typename T>
struct has_eval_score_only<T, std::void_t<decltype(std::declval<const T&>().evaluate_score_only(0))>>
    : std::true_type {};
template <typename T>
inline constexpr bool has_eval_score_only_v = has_eval_score_only<T>::value;

// SFINAE trait for sigma-only evaluation (avoids double 64-pattern eval in MPC gate)
template <typename T, typename = void>
struct has_eval_sigma_only : std::false_type {};
template <typename T>
struct has_eval_sigma_only<T, std::void_t<
    decltype(std::declval<const T&>().evaluate_sigma_only(0)),
    decltype(std::declval<const T&>().use_sigma())>>
    : std::true_type {};
template <typename T>
inline constexpr bool has_eval_sigma_only_v = has_eval_sigma_only<T>::value;

// SFINAE trait for zero-re-inversion d=2 static score evaluation
template <typename T, typename = void>
struct has_eval_score_from_d2_state : std::false_type {};
template <typename T>
struct has_eval_score_from_d2_state<T, std::void_t<
    decltype(std::declval<const T&>().eval_score_from_d2_state(
        std::declval<int>(), std::declval<const typename T::PreInvertedState&>()))>>
    : std::true_type {};
template <typename T>
inline constexpr bool has_eval_score_from_d2_state_v = has_eval_score_from_d2_state<T>::value;

// Phase E35-A: SFINAE trait for two-stage Lazy-NL d=2 static-MPC evaluation
template <typename T, typename = void>
struct has_eval_score_from_d2_state_lazy : std::false_type {};
template <typename T>
struct has_eval_score_from_d2_state_lazy<T, std::void_t<
    decltype(std::declval<const T&>().eval_score_from_d2_state_lazy(
        std::declval<int>(), std::declval<const typename T::PreInvertedState&>(),
        std::declval<int>(), std::declval<int>(), std::declval<int>()))>>
    : std::true_type {};
template <typename T>
inline constexpr bool has_eval_score_from_d2_state_lazy_v = has_eval_score_from_d2_state_lazy<T>::value;

// SFINAE trait: whether evaluator supports fused parent-level d=1 NWS batch evaluation
template <typename T, typename = void>
struct has_d1_batch_v3_pure : std::false_type {};
template <typename T>
struct has_d1_batch_v3_pure<T, std::void_t<decltype(std::declval<const T&>().has_v3_pure_ds32())>>
    : std::true_type {};
template <typename T>
inline constexpr bool has_d1_batch_v3_pure_v = has_d1_batch_v3_pure<T>::value;

template <typename T, bool = has_reg_diff_v<T>>
struct pre_inv_state_helper { using type = int; };
template <typename T>
struct pre_inv_state_helper<T, true> { using type = typename T::PreInvertedState; };
template <typename T>
using pre_inv_state_t = typename pre_inv_state_helper<T>::type;

template <typename Eval>
inline void apply_mpc_fg_overrides(Eval& ev, const MpcTable* mpc) noexcept {
    if constexpr (has_cascade_fg_v<Eval>) {
        if (mpc != nullptr && mpc->has_eofm_fg() && !ev.has_explicit_fg_params()) {
            auto fg = ev.fast_gate_params();
            for (const auto& r : mpc->eofm_fg_rows()) {
                if (r.stage < Eval::kNumStages && r.mode < 2) {
                    fg.params[r.stage][r.mode] = typename Eval::StageGateParams{
                        r.c1_q8, r.b1, r.c2_q8, r.b2
                    };
                }
            }
            ev.set_fast_gate_params(fg, false);
        }
    } else {
        (void)ev;
        (void)mpc;
    }
}

} // namespace detail

// Zero-cost compile-time evaluator-parameterized SearchEngine.
// Supports both 1-thread independent self-play and 4-thread Lazy SMP.
template <typename Eval>
class SearchEngine {
public:
    SearchEngine(TranspositionTable& tt, const MpcTable* mpc = nullptr, Eval eval = Eval{})
        : tt_(tt), mpc_(mpc), base_eval_(eval) {
        detail::apply_mpc_fg_overrides(base_eval_, mpc_);
    }

    ~SearchEngine() {
        shutdown_pool();
    }

    SearchEngine(const SearchEngine&) = delete;
    SearchEngine& operator=(const SearchEngine&) = delete;

    void set_mpc(const MpcTable* mpc) noexcept {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        mpc_ = mpc;
        detail::apply_mpc_fg_overrides(base_eval_, mpc_);
        ++eval_epoch_;
    }
    void set_endgame_mo(std::shared_ptr<const eval::EndgameMoEval> mo) noexcept { mo_eval_ = std::move(mo); }
    const eval::EndgameMoEval* endgame_mo() const noexcept { return mo_eval_.get(); }
    void set_midgame_mo(std::shared_ptr<const eval::MidMoEval> mo) noexcept { mid_mo_eval_ = std::move(mo); }
    const eval::MidMoEval* midgame_mo() const noexcept { return mid_mo_eval_.get(); }
    const LocalEndgameTT* main_local_tt() const noexcept { return main_local_tt_.get(); }
    const detail::CorrectionHistory* main_corr_hist() const noexcept { return main_corr_hist_.get(); }
    void clear_aux_tt() noexcept {
        pv_tt_.clear();
        if (main_local_tt_) main_local_tt_->clear();
        if (main_corr_hist_) main_corr_hist_->clear();
        {
            std::lock_guard<std::mutex> lk(pool_mtx_);
            ++aux_epoch_;
        }
        last_real_mid_d_   = 0;
        last_real_mid_ms_  = 0.0;
        last_real_mid_ply_ = -1;
    }

    void bump_generation() noexcept { gen_ = static_cast<uint8_t>((gen_ + 1) & 0x0F); }
    uint8_t generation() const noexcept { return gen_; }

    uint8_t resolve_midgame_mpc_level(const SearchConfig& cfg) const noexcept {
        if (!cfg.mpc_enabled || mpc_ == nullptr || cfg.mpc_level == 0u) return 0u;
        return MpcTable::midgame_mpc_level_for_t(cfg.mpc_t_base);
    }

    // Prove via TT bounds or a narrow NWS on (cP, cO) that playing `sq` from (P, O)
    // yields score >= threshold (i.e. child value <= -threshold).
    bool prove_move_ge(uint64_t P, uint64_t O, int sq, int depth, int ply,
                       int threshold, const SearchConfig& cfg, uint64_t& out_nodes) noexcept {
        if (sq < 0 || sq >= 64) return false;
        const uint64_t fl = bb::calc_flip(P, O, sq);
        if (fl == 0ULL) return false;
        const uint64_t cP = O ^ fl;
        const uint64_t cO = P ^ fl ^ (1ULL << sq);
        const int c_empties = 64 - bb::popcount(cP | cO);
        const int c_depth = std::max(0, depth - 1);
        const uint8_t mpc_lvl = resolve_midgame_mpc_level(cfg);

        TTData ctd{};
        if (tt_.probe(hash_board(cP, cO), ctd)) {
            if (ctd.is_exact && ctd.mpc_level == 0 && ctd.depth >= c_empties) {
                if (ctd.score_lo > -SCORE_INF && -static_cast<int>(ctd.score_lo) * SCORE_UNIT < threshold) {
                    return false;
                }
                if (ctd.score_hi < SCORE_INF && -static_cast<int>(ctd.score_hi) * SCORE_UNIT >= threshold) {
                    return true;
                }
            } else if (!ctd.is_exact && ctd.depth >= c_depth && ctd.mpc_level <= mpc_lvl) {
                if (ctd.score_lo > -SCORE_INF && -static_cast<int>(ctd.score_lo) < threshold) {
                    return false;
                }
                if (ctd.score_hi < SCORE_INF && -static_cast<int>(ctd.score_hi) >= threshold) {
                    return true;
                }
            }
        }

        const int t = std::clamp(-threshold, -SCORE_INF + 2, SCORE_INF - 2);
        Eval ev = base_eval_;
        ev.reset(cP, cO);
        detail::ThreadState ts{};
        ts.tid = 0;
        ts.nodes = 0;
        std::atomic<bool> never_stop{false};
        ts.abort = AbortGuard{&never_stop, false, {}, false};
        ts.clear_heuristics();
        if (cfg.use_corr_hist && main_corr_hist_) {
            ts.corr_hist = main_corr_hist_.get();
            ts.corr_scale_q8 = static_cast<int32_t>(std::lround(static_cast<double>(cfg.corr_hist_scale) * 256.0));
        }

        const int sc = pvs(cP, cO, c_depth, t, t + 1, ply + 1, false, mpc_lvl, cfg, ev, ts);
        out_nodes += ts.nodes;
        if (std::abs(sc) >= SCORE_ABORT) return false;
        return sc <= t;
    }

    // Phase E14-B: Lightweight 2nd-best move probe immediately after search()
    // on the same (P, O, ply) with TT already populated.
    // Searches all legal moves except best_sq at `probe_depth` with MPC `mpc_t`
    // via PVS/NWS, without any leaf re-search.
    bool find_second_best_move(uint64_t P, uint64_t O, int ply, int best_sq, int best_score,
                               int probe_depth, float mpc_t, const SearchConfig& base_cfg,
                               int& out_sq2, int& out_sc2, uint64_t& out_nodes,
                               int alpha_floor = -SCORE_INF) noexcept {
        (void)best_score;
        out_sq2 = MOVE_NONE;
        out_sc2 = -SCORE_INF;

        uint64_t moves = bb::get_moves(P, O);
        if (best_sq >= 0 && best_sq < 64) {
            moves &= ~(1ULL << best_sq);
        }
        if (moves == 0ULL) return false;

        const int empties = 64 - bb::popcount(P | O);
        const int eff_depth = std::clamp(probe_depth, 1, std::max(1, empties));

        SearchConfig cfg = base_cfg;
        cfg.max_depth     = eff_depth;
        cfg.time_limit_ms = 0;
        cfg.num_threads   = 1;
        cfg.mpc_enabled   = (mpc_ != nullptr && mpc_t > 0.0f);
        cfg.mpc_t_base    = mpc_t;
        cfg.mpc_level     = cfg.mpc_enabled ? MpcTable::midgame_mpc_level_for_t(mpc_t) : 0u;
        const uint8_t mpc_lvl = cfg.mpc_level;

        Eval ev = base_eval_;
        ev.reset(P, O);
        detail::ThreadState ts{};
        ts.tid = 0;
        ts.nodes = 0;
        std::atomic<bool> never_stop{false};
        ts.abort = AbortGuard{&never_stop, false, {}, false};
        ts.clear_heuristics();
        if (cfg.use_corr_hist && main_corr_hist_) {
            ts.corr_hist = main_corr_hist_.get();
            ts.corr_scale_q8 = static_cast<int32_t>(std::lround(static_cast<double>(cfg.corr_hist_scale) * 256.0));
        }

        // Order alternative moves using TT hints (tt_m2 / tt_m1) + fast 1-ply eval
        const uint64_t key = hash_board(P, O);
        TTData td{};
        uint8_t tt_hint = MOVE_NONE;
        if (pv_tt_probe_fast(key, td, true)) {
            if (td.second_move < 64 && td.second_move != best_sq) tt_hint = td.second_move;
            else if (td.best_move < 64 && td.best_move != best_sq) tt_hint = td.best_move;
        }
        if (tt_hint == MOVE_NONE && tt_probe_fast(key, td, true)) {
            if (td.second_move < 64 && td.second_move != best_sq) tt_hint = td.second_move;
            else if (td.best_move < 64 && td.best_move != best_sq) tt_hint = td.best_move;
        }

        [[maybe_unused]] detail::pre_inv_state_t<Eval> root_mo_st{};
        if constexpr (detail::has_reg_diff_v<Eval>) {
            ev.prepare_d1_state(root_mo_st);
        }

        struct AltMove {
            uint64_t cP;
            uint64_t cO;
            uint64_t fl;
            int ord;
            uint8_t sq;
        };
        AltMove list[MAX_MOVES];
        int n = 0;
        const bb::FlipContextHybrid fctx(P, O);
        uint64_t m = moves;
        while (m) {
            const int sq = bb::ctz(m);
            m &= (m - 1);
            const uint64_t fl = fctx.calc_flip_unchecked(sq);
            const uint64_t cP = O ^ fl;
            const uint64_t cO = P ^ fl ^ (1ULL << sq);
            int ord;
            if (sq == tt_hint) {
                ord = 1 << 30;
            } else if (cP == 0ULL) {
                ord = 1 << 29;
            } else {
                int child_eval;
                if constexpr (detail::has_mo_delta_v<Eval>) {
                    child_eval = ev.eval_mo_delta_neon(root_mo_st, sq, fl, ply + 1);
                } else if constexpr (detail::has_reg_diff_v<Eval>) {
                    child_eval = ev.eval_linear64_delta_neon(root_mo_st, sq, fl, ply + 1);
                } else {
                    child_eval = ev.evaluate_stateless_fast(cP, cO, ply + 1).score;
                }
                ord = -child_eval;
            }
            list[n++] = AltMove{cP, cO, fl, ord, static_cast<uint8_t>(sq)};
        }

        int alpha = std::max(-SCORE_INF, alpha_floor);
        const int beta = SCORE_INF;
        int best_val = -SCORE_INF;
        int best_alt = MOVE_NONE;

        for (int i = 0; i < n; ++i) {
            int best_idx = i;
            for (int j = i + 1; j < n; ++j) {
                if (list[j].ord > list[best_idx].ord) best_idx = j;
            }
            if (best_idx != i) std::swap(list[i], list[best_idx]);
            const AltMove& am = list[i];

            int sc;
            if (am.cP == 0ULL) {
                sc = 64 * SCORE_UNIT;
            } else {
                if constexpr (Eval::kIncremental) {
                    ev.make_move(P, O, am.sq, am.fl);
                }
                if (i == 0) {
                    sc = -pvs(am.cP, am.cO, eff_depth - 1, -beta, -alpha, ply + 1, true,
                              mpc_lvl, cfg, ev, ts, am.sq);
                } else {
                    sc = -pvs(am.cP, am.cO, eff_depth - 1, -alpha - 1, -alpha, ply + 1, false,
                              mpc_lvl, cfg, ev, ts, am.sq);
                    if (sc > alpha && sc < beta && std::abs(sc) < SCORE_ABORT) {
                        sc = -pvs(am.cP, am.cO, eff_depth - 1, -beta, -alpha, ply + 1, true,
                                  mpc_lvl, cfg, ev, ts, am.sq);
                    }
                }
                if constexpr (Eval::kIncremental) {
                    ev.unmake_move(P, O, am.sq, am.fl);
                }
            }

            if (std::abs(sc) >= SCORE_ABORT) break;
            if (sc > best_val) {
                best_val = sc;
                best_alt = static_cast<int>(am.sq);
                if (sc > alpha) alpha = sc;
            }
        }

        out_nodes += ts.nodes;
        if (best_alt < 0 || best_alt >= 64) return false;
        if (alpha_floor > -SCORE_INF && best_val <= alpha_floor) return false;
        out_sq2 = best_alt;
        out_sc2 = std::clamp(best_val, -SCORE_MAX, SCORE_MAX);
        return true;
    }

    // Fast non-MPC full-width iterative deepening 1..max_depth for MPC calibration.
    void search_depths_for_mpc(uint64_t P, uint64_t O, int ply, int max_depth,
                               std::array<int, MpcTable::kMaxDepth + 1>& out_scores,
                               std::array<bool, MpcTable::kMaxDepth + 1>& out_valid,
                               uint64_t& out_nodes) noexcept {
        out_scores.fill(0);
        out_valid.fill(false);
        const int empties = 64 - bb::popcount(P | O);
        const int limit = std::min({max_depth, empties - 1, MpcTable::kMaxDepth});
        if (limit < 1 || bb::get_moves(P, O) == 0ULL) return;

        bump_generation();
        SearchConfig cfg{};
        cfg.max_depth = limit;
        cfg.endgame_exact_empties = 0;
        cfg.endgame_mpc_empties = 0;
        cfg.num_threads = 1;
        cfg.mpc_enabled = false;
        cfg.disable_lmr = true;

        Eval ev = base_eval_;
        ev.reset(P, O);
        out_scores[0] = std::clamp<int>(ev.evaluate(P, O, ply).score, -SCORE_MAX, SCORE_MAX);
        out_valid[0] = true;

        detail::ThreadState ts{};
        ts.tid = 0;
        ts.nodes = 0;
        std::atomic<bool> never_stop{false};
        ts.abort = AbortGuard{&never_stop, false, {}, false};
        ts.clear_heuristics();

        int best_m = bb::ctz(bb::get_moves(P, O));
        for (int d = 1; d <= limit; ++d) {
            int sc = search_root(P, O, d, ply, 0, cfg, ev, ts, best_m);
            if (std::abs(sc) >= SCORE_ABORT) break;
            out_scores[d] = std::clamp(sc, -SCORE_MAX, SCORE_MAX);
            out_valid[d] = true;
        }
        out_nodes += ts.nodes;
    }

    // E10-B: Clean single-depth non-MPC, non-LMR search with fresh TT per depth for non-circular MPC calibration.
    bool search_single_depth_clean(uint64_t P, uint64_t O, int ply, int depth,
                                   int& out_score, uint64_t& out_nodes) noexcept {
        out_score = 0;
        if (depth <= 0) {
            Eval ev = base_eval_;
            ev.reset(P, O);
            out_score = std::clamp<int>(ev.evaluate(P, O, ply).score, -SCORE_MAX, SCORE_MAX);
            return true;
        }
        if (bb::get_moves(P, O) == 0ULL) return false;
        tt_.clear();
        pv_tt_.clear();
        last_real_mid_d_   = 0;
        last_real_mid_ms_  = 0.0;
        last_real_mid_ply_ = -1;
        bump_generation();
        SearchConfig cfg{};
        cfg.max_depth = depth;
        cfg.endgame_exact_empties = 0;
        cfg.endgame_mpc_empties = 0;
        cfg.num_threads = 1;
        cfg.mpc_enabled = false;
        cfg.disable_lmr = true;

        Eval ev = base_eval_;
        ev.reset(P, O);
        detail::ThreadState ts{};
        ts.tid = 0;
        ts.nodes = 0;
        std::atomic<bool> never_stop{false};
        ts.abort = AbortGuard{&never_stop, false, {}, false};
        ts.clear_heuristics();

        int best_m = bb::ctz(bb::get_moves(P, O));
        const int sc = search_root(P, O, depth, ply, 0, cfg, ev, ts, best_m);
        out_nodes += ts.nodes;
        if (std::abs(sc) >= SCORE_ABORT) return false;
        out_score = std::clamp(sc, -SCORE_MAX, SCORE_MAX);
        return true;
    }

    // Calibrated-table iterative deepening 1..max_depth (used for two-stage d=11..14 calibration).
    void search_depths_for_mpc_with_table(uint64_t P, uint64_t O, int ply, int max_depth,
                                          float mpc_t_base,
                                          std::array<int, MpcTable::kMaxDepth + 1>& out_scores,
                                          std::array<bool, MpcTable::kMaxDepth + 1>& out_valid,
                                          uint64_t& out_nodes) noexcept {
        out_scores.fill(0);
        out_valid.fill(false);
        const int empties = 64 - bb::popcount(P | O);
        const int limit = std::min({max_depth, empties - 1, MpcTable::kMaxDepth});
        if (limit < 1 || bb::get_moves(P, O) == 0ULL) return;

        bump_generation();
        SearchConfig cfg{};
        cfg.max_depth = limit;
        cfg.endgame_exact_empties = 0;
        cfg.endgame_mpc_empties = 0;
        cfg.num_threads = 1;
        cfg.mpc_enabled = (mpc_ != nullptr);
        cfg.mpc_t_base = mpc_t_base;
        cfg.disable_lmr = true;
        const uint8_t mpc_lvl = resolve_midgame_mpc_level(cfg);

        Eval ev = base_eval_;
        ev.reset(P, O);

        detail::ThreadState ts{};
        ts.tid = 0;
        ts.nodes = 0;
        std::atomic<bool> never_stop{false};
        ts.abort = AbortGuard{&never_stop, false, {}, false};
        ts.clear_heuristics();

        int best_m = bb::ctz(bb::get_moves(P, O));
        for (int d = 1; d <= limit; ++d) {
            int sc = search_root(P, O, d, ply, mpc_lvl, cfg, ev, ts, best_m);
            if (std::abs(sc) >= SCORE_ABORT) break;
            out_scores[d] = std::clamp(sc, -SCORE_MAX, SCORE_MAX);
            out_valid[d] = true;
        }
        out_nodes += ts.nodes;
    }

    // Fast non-MPC full-width fixed-depth search (and optional midgame MPC probe for Endgame MPC calib).
    int search_fixed_depth_for_eg_calib(uint64_t P, uint64_t O, int ply, int depth,
                                        bool use_mpc, float mpc_t_base,
                                        uint64_t& out_nodes) noexcept {
        const int empties = 64 - bb::popcount(P | O);
        const int limit = std::clamp(depth, 1, std::max(1, empties - 1));
        if (bb::get_moves(P, O) == 0ULL) {
            Eval ev = base_eval_;
            ev.reset(P, O);
            return std::clamp<int>(ev.evaluate(P, O, ply).score, -SCORE_MAX, SCORE_MAX);
        }

        bump_generation();
        SearchConfig cfg{};
        cfg.max_depth = limit;
        cfg.endgame_exact_empties = 0;
        cfg.endgame_mpc_empties = 0;
        cfg.num_threads = 1;
        cfg.mpc_enabled = (use_mpc && mpc_ != nullptr);
        cfg.mpc_t_base = mpc_t_base;
        const uint8_t mpc_lvl = resolve_midgame_mpc_level(cfg);

        Eval ev = base_eval_;
        ev.reset(P, O);

        detail::ThreadState ts{};
        ts.tid = 0;
        ts.nodes = 0;
        std::atomic<bool> never_stop{false};
        ts.abort = AbortGuard{&never_stop, false, {}, false};
        ts.clear_heuristics();

        int best_m = bb::ctz(bb::get_moves(P, O));
        int score = std::clamp<int>(ev.evaluate(P, O, ply).score, -SCORE_MAX, SCORE_MAX);
        for (int d = 1; d <= limit; ++d) {
            int sc = search_root(P, O, d, ply, mpc_lvl, cfg, ev, ts, best_m);
            if (std::abs(sc) >= SCORE_ABORT) break;
            score = std::clamp(sc, -SCORE_MAX, SCORE_MAX);
        }
        out_nodes += ts.nodes;
        return score;
    }

    int search_fixed_depth_nompc(uint64_t P, uint64_t O, int ply, int depth,
                                 uint64_t& out_nodes) noexcept {
        return search_fixed_depth_for_eg_calib(P, O, ply, depth, false, 1.55f, out_nodes);
    }

    SearchResult search(uint64_t P, uint64_t O, int ply, const SearchConfig& cfg,
                        TreeStrapCollector* ts_collector = nullptr,
                        FastGateTraceCollector* fg_collector = nullptr) {
        bump_generation();
        stop_flag_.store(false, std::memory_order_relaxed);
        shared_in_ladder_.store(false, std::memory_order_relaxed);
        shared_ladder_stage_.store(-1, std::memory_order_relaxed);
        if (ts_collector != nullptr) ts_collector->clear_move();

        const int num_threads = std::max(1, cfg.num_threads);
        const auto start_tp = std::chrono::steady_clock::now();
        const bool has_deadline = (cfg.time_limit_ms > 0);
        auto deadline = start_tp + std::chrono::milliseconds(std::max(1, cfg.time_limit_ms));

        const int empties = 64 - bb::popcount(P | O);
        if (empties == 0) {
            int sc = final_disc_diff(P, O) * SCORE_UNIT;
            return SearchResult{MOVE_NONE, sc, 0, 1, true};
        }

        uint64_t root_moves = bb::get_moves(P, O);
        if (root_moves == 0ULL) {
            if (bb::get_moves(O, P) == 0ULL) {
                int sc = final_disc_diff(P, O) * SCORE_UNIT;
                return SearchResult{MOVE_NONE, sc, 0, 1, true};
            }
            if ((cfg.time_limit_ms > 0 || cfg.soft_time_limit_ms > 0) &&
                ts_collector == nullptr && fg_collector == nullptr) {
                return SearchResult{MOVE_PASS, 0, 1, 1, false};
            }
            // Forced pass: search opponent and negate result
            SearchResult opp = search(O, P, ply, cfg, ts_collector, fg_collector);
            opp.best_move = MOVE_PASS;
            opp.score = -opp.score;
            return opp;
        }
        if ((root_moves & (root_moves - 1)) == 0ULL &&
            (cfg.time_limit_ms > 0 || cfg.soft_time_limit_ms > 0)) {
            return SearchResult{bb::ctz(root_moves), 0, 1, 1, false};
        }

        // Initialize safe fallback before any depth completes (TT move or 1-ply eval best; never blind ctz)
        const bool st = (num_threads <= 1);
        Eval main_eval = base_eval_;
        main_eval.reset(P, O);
        SearchResult best_res{};
        int init_move = MOVE_NONE;
        {
            TTData init_td{};
            if (tt_probe_fast(hash_board(P, O), init_td, st) &&
                init_td.best_move < 64 && ((root_moves >> init_td.best_move) & 1ULL)) {
                init_move = static_cast<int>(init_td.best_move);
            } else {
                int best_1ply = -SCORE_INF;
                uint64_t rem_m = root_moves;
                while (rem_m) {
                    const int sq = bb::ctz(rem_m);
                    rem_m &= rem_m - 1;
                    const uint64_t fl = bb::calc_flip(P, O, sq);
                    const uint64_t cP = O ^ fl;
                    const uint64_t cO = P ^ fl ^ (1ULL << sq);
                    int sc = 0;
                    if (empties == 1) {
                        sc = final_disc_diff(cO, cP) * SCORE_UNIT;
                    } else {
                        const uint64_t cm = bb::get_moves(cP, cO);
                        if (cm == 0ULL && bb::get_moves(cO, cP) == 0ULL) {
                            sc = final_disc_diff(cO, cP) * SCORE_UNIT;
                        } else if (cm == 0ULL) {
                            main_eval.make_move(P, O, sq, fl);
                            main_eval.make_pass();
                            sc = main_eval.evaluate(cO, cP, ply + 1).score;
                            main_eval.unmake_pass();
                            main_eval.unmake_move(P, O, sq, fl);
                        } else {
                            main_eval.make_move(P, O, sq, fl);
                            sc = -main_eval.evaluate(cP, cO, ply + 1).score;
                            main_eval.unmake_move(P, O, sq, fl);
                        }
                    }
                    if (sc > best_1ply || init_move == MOVE_NONE) {
                        best_1ply = sc;
                        init_move = sq;
                    }
                }
            }
        }
        best_res.best_move = (init_move != MOVE_NONE) ? init_move : bb::ctz(root_moves);
        best_res.score = std::clamp<int>(main_eval.evaluate(P, O, ply).score, -SCORE_MAX, SCORE_MAX);
        best_res.completed_depth = 0;
        best_res.exact_endgame = false;

        const bool has_soft   = (cfg.soft_time_limit_ms > 0);
        double cur_soft_ms    = static_cast<double>(cfg.soft_time_limit_ms);
        const double hard_cap = has_deadline ? static_cast<double>(std::max(1, cfg.time_limit_ms))
                                             : (cur_soft_ms * 2.2);

        const bool ladder_timed = cfg.endgame_ladder && (has_soft || has_deadline);
        const int rem_for_sd = (cfg.remaining_game_ms > 0)
            ? cfg.remaining_game_ms
            : std::max(cfg.time_limit_ms, cfg.soft_time_limit_ms * 6);
        if (ply < last_real_mid_ply_) {
            last_real_mid_d_   = 0;
            last_real_mid_ms_  = 0.0;
            last_real_mid_ply_ = -1;
        }
        const int ladder_start_empties = std::max(25, std::min(cfg.endgame_mpc_empties, MpcTable::kEgMpcMaxEmpties));
        const bool use_eg_ladder = ladder_timed && (empties <= ladder_start_empties);

        const int eff_exact_eg = use_eg_ladder
            ? 16
            : ((has_deadline && cfg.time_limit_ms < 100)
                   ? std::min(cfg.endgame_exact_empties, 19)
                   : cfg.endgame_exact_empties);
        const int eff_wld_eg = use_eg_ladder
            ? 0
            : ((has_deadline && cfg.time_limit_ms < 100)
                   ? std::min(cfg.endgame_wld_empties, 21)
                   : cfg.endgame_wld_empties);

        const bool exact_eg = (empties <= eff_exact_eg);
        const bool wld_eg   = (!ladder_timed && !exact_eg && eff_wld_eg > eff_exact_eg &&
                               empties <= eff_wld_eg);
        const bool sel_eg   = (!ladder_timed && !exact_eg && cfg.mpc_enabled && mpc_ != nullptr &&
                               cfg.endgame_mpc_empties > eff_exact_eg &&
                               empties <= cfg.endgame_mpc_empties &&
                               mpc_->has_eg_entries());
        const bool ladder_stages = use_eg_ladder && !exact_eg;
        const int sel_warmup_cap = (empties >= 27) ? 10 : 8;
        int warmup_depth = exact_eg
            ? ((empties <= 12) ? 0 : std::min(6, empties - 2))
            : (ladder_stages
                   ? ((empties <= 20)
                          ? std::min({cfg.max_depth, 8, std::max(1, empties - 2)})
                          : (empties == 21
                                 ? std::min(cfg.max_depth, 10)
                                 : (empties == 22
                                        ? std::min(cfg.max_depth, 12)
                                        : std::min(cfg.max_depth, 16))))
                   : (wld_eg ? std::min({cfg.max_depth, 8, std::max(1, empties - 2)})
                             : (sel_eg ? std::min({cfg.max_depth, sel_warmup_cap, std::max(1, empties - 2)})
                                       : std::min(cfg.max_depth, empties))));
        if ((exact_eg || ladder_stages) && empties <= 28 && ts_collector == nullptr && fg_collector == nullptr) {
            TTData root_td{};
            if (tt_probe_fast(hash_board(P, O), root_td, st) && root_td.is_exact &&
                root_td.mpc_level == 0 && root_td.depth >= empties) {
                if (root_td.score_lo == root_td.score_hi &&
                    root_td.best_move < 64 && ((root_moves >> root_td.best_move) & 1ULL)) {
                    best_res.best_move = static_cast<int>(root_td.best_move);
                    best_res.score = std::clamp(static_cast<int>(root_td.score_lo) * SCORE_UNIT, -SCORE_MAX, SCORE_MAX);
                    best_res.completed_depth = empties;
                    best_res.exact_endgame = true;
                    best_res.nodes = 1;
                    return best_res;
                }
                // Partial bound only (score_lo != score_hi): keep warmup & safety ladder; only seed best_move if legal.
                if (root_td.best_move < 64 && ((root_moves >> root_td.best_move) & 1ULL)) {
                    best_res.best_move = static_cast<int>(root_td.best_move);
                }
            }
        }
        const int target_depth = (exact_eg || wld_eg || sel_eg || ladder_stages) ? empties : warmup_depth;
        const int num_workers = num_threads - 1;
        if (num_workers > 0) {
            ensure_workers(num_workers);
            {
                std::lock_guard<std::mutex> lk(pool_mtx_);
                job_P_ = P;
                job_O_ = O;
                job_ply_ = ply;
                job_target_depth_ = target_depth;
                job_cfg_ = cfg;
                job_deadline_ = deadline;
                job_has_deadline_ = has_deadline;
                std::fill(worker_nodes_.begin(), worker_nodes_.end(), 0ULL);
                active_workers_ = num_workers;
                ++job_epoch_;
            }
            pool_cv_.notify_all();
        }

        detail::ThreadState main_ts{};
        main_ts.tid = 0;
        main_ts.nodes = 0;
        main_ts.abort = AbortGuard{&stop_flag_, has_deadline, deadline, true};
        main_ts.fg_collector = fg_collector;
        main_ts.clear_heuristics();
        if (cfg.use_local_tt && (exact_eg || wld_eg || sel_eg || ladder_stages || empties <= MpcTable::kEgMpcMaxEmpties)) {
            if (!main_local_tt_) main_local_tt_ = std::make_unique<LocalEndgameTT>();
            main_ts.local_tt = main_local_tt_.get();
        }
        if (cfg.use_corr_hist) {
            if (!main_corr_hist_) main_corr_hist_ = std::make_unique<detail::CorrectionHistory>();
            main_ts.corr_hist = main_corr_hist_.get();
            main_ts.corr_scale_q8 = static_cast<int32_t>(std::lround(static_cast<double>(cfg.corr_hist_scale) * 256.0));
        }

        const uint8_t mpc_lvl = resolve_midgame_mpc_level(cfg);
        const bool midgame_id = (!exact_eg && !wld_eg && !sel_eg && !ladder_stages);
        const bool use_d2_step = (midgame_id && ts_collector == nullptr && fg_collector == nullptr && warmup_depth >= 5);
        int start_d = 1;
        int inh_tt_d = 0;
        if (ladder_stages && warmup_depth > 0) {
            start_d = (warmup_depth & 1) ? 1 : 2;
        } else if (use_d2_step) {
            start_d = has_soft ? 2 : ((warmup_depth & 1) ? 1 : 2);
        }
        if (midgame_id && ts_collector == nullptr && fg_collector == nullptr && warmup_depth >= 6) {
            TTData root_td{};
            if (tt_probe_fast(hash_board(P, O), root_td, st) &&
                !root_td.is_exact &&
                root_td.mpc_level <= mpc_lvl &&
                root_td.depth >= 6 &&
                root_td.score_lo == root_td.score_hi &&
                root_td.best_move < 64 && ((root_moves >> root_td.best_move) & 1ULL)) {
                best_res.best_move = static_cast<int>(root_td.best_move);
                best_res.score = std::clamp<int>(root_td.score_lo, -SCORE_MAX, SCORE_MAX);
                const int inh_d = std::min(warmup_depth, static_cast<int>(root_td.depth));
                inh_tt_d = inh_d;
                start_d = std::max(4, std::min(warmup_depth, inh_d - 4));
                if (use_d2_step && has_soft) {
                    if ((start_d & 1) != 0) start_d = std::max(2, start_d - 1);
                } else if (!has_soft && ((warmup_depth - start_d) & 1) != 0 && start_d > 1) {
                    --start_d;
                }
            }
        }

        int prev_move  = best_res.best_move;
        int prev_score = best_res.score;
        int last_dscore = 0;
        bool has_prev_iter = false;
        int stable_cnt = 0;
        bool extended  = false;
        int  crisis_level = 0;
        double cur_hard_ms = hard_cap;
        const double base_soft_ms = cur_soft_ms;
        double prev_iter_ms = 0.0;
        bool prev_iter_real = false;
        int prev_step = 0;
        double ebf_2ply = 5.0;

        auto maybe_extend_midgame_crisis = [&](double soft_mult, bool allow_hard_bump) noexcept {
            if (!midgame_id || !has_soft) return;
            double safe_rem_floor = hard_cap;
            if (cfg.remaining_game_ms > 0) {
                int floor_rem = 0;
                if (cfg.tm_eg_reserve_ms > 0) {
                    const int usable_rem = std::max(5, cfg.remaining_game_ms - std::min(15, std::max(0, cfg.remaining_game_ms / 32)));
                    floor_rem = eg_reserve_floor_ms(empties, usable_rem, cfg.tm_eg_reserve_ms);
                }
                safe_rem_floor = std::max(hard_cap, static_cast<double>(cfg.remaining_game_ms) - std::max(80.0, static_cast<double>(floor_rem)));
            }
            const double rem_frac_cap = (cfg.remaining_game_ms > 0)
                ? (static_cast<double>(cfg.remaining_game_ms) * 0.28)
                : hard_cap;
            const double hard_crisis = std::min({
                std::min(base_soft_ms * 2.6, hard_cap * 1.4),
                rem_frac_cap,
                safe_rem_floor
            });
            const double max_soft = std::max(hard_cap, hard_crisis);
            const double next_soft = std::min(max_soft, base_soft_ms * soft_mult);
            if (next_soft > cur_soft_ms) {
                cur_soft_ms = next_soft;
            }
            if (allow_hard_bump && has_deadline && hard_crisis > cur_hard_ms + 5.0) {
                cur_hard_ms = hard_crisis;
                deadline = start_tp + std::chrono::milliseconds(
                    std::max(1, static_cast<int>(std::lround(cur_hard_ms)))
                );
                main_ts.abort.deadline = deadline;
            }
        };

        for (int d = start_d; d <= warmup_depth; ) {
            const uint64_t iter_nodes_before = main_ts.nodes;
            const auto iter_t0 = std::chrono::steady_clock::now();
            if ((d > start_d || best_res.completed_depth > 0) && has_deadline && iter_t0 >= deadline) {
                stop_flag_.store(true, std::memory_order_relaxed);
                break;
            }
            int iter_move = best_res.best_move;
            bool iter_easy_move = false;
            double iter_pv_share = 1.0;
            bool iter_asp_fail_low = false;
            const bool collect_here = (!exact_eg && !wld_eg && !sel_eg && !ladder_stages && ts_collector != nullptr && d == target_depth);
            if (collect_here) {
                ts_collector->reset_move(hash_board(P, O));
                main_ts.ts_collector = ts_collector;
            }
            int sc = 0;
            if (d >= 7 && has_prev_iter && !exact_eg && !wld_eg && !sel_eg && !ladder_stages && !collect_here &&
                std::abs(best_res.score) < SCORE_MAX - 512) {
                int delta;
                if (last_dscore > 96) {
                    delta = std::clamp(last_dscore + 64, 112, 256);
                } else {
                    delta = (stable_cnt >= 1 && d >= 10) ? 96 : 128;
                }
                int aw_a  = std::max(-SCORE_INF, best_res.score - delta);
                int aw_b  = std::min( SCORE_INF, best_res.score + delta);
                while (true) {
                    iter_move = best_res.best_move;
                    iter_easy_move = false;
                    sc = search_root_window(P, O, d, aw_a, aw_b, ply, mpc_lvl, cfg, main_eval, main_ts,
                                            iter_move, &iter_easy_move, SCORE_INF, &iter_pv_share);
                    if (std::abs(sc) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) break;
                    if (sc <= aw_a && aw_a > -SCORE_INF) {
                        iter_asp_fail_low = true;
                        const auto now_fl = std::chrono::steady_clock::now();
                        const double el_fl = std::chrono::duration<double, std::milli>(now_fl - start_tp).count();
                        if (has_soft && d >= 10 && el_fl >= cur_soft_ms * 0.60) {
                            const bool allow_hb = (d > inh_tt_d && sc <= best_res.score - 192);
                            maybe_extend_midgame_crisis(1.80, allow_hb);
                        }
                        delta = std::max(delta * 2, 256);
                        aw_a = (delta >= SCORE_MAX) ? -SCORE_INF : std::max(-SCORE_INF, sc - delta);
                    } else if (sc >= aw_b && aw_b < SCORE_INF) {
                        delta = std::max(delta * 2, 256);
                        aw_b = (delta >= SCORE_MAX) ? SCORE_INF : std::min(SCORE_INF, sc + delta);
                    } else {
                        break;
                    }
                }
            } else {
                sc = search_root(P, O, d, ply, mpc_lvl, cfg, main_eval, main_ts,
                                 iter_move, &iter_easy_move, SCORE_INF, &iter_pv_share);
            }
            if (collect_here) {
                main_ts.ts_collector = nullptr;
            }
            if (std::abs(sc) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                stop_flag_.store(true, std::memory_order_relaxed);
                if (ts_collector != nullptr) ts_collector->clear_move();
                break;
            }
            const auto iter_t1 = std::chrono::steady_clock::now();
            const uint64_t iter_nodes = main_ts.nodes - iter_nodes_before;
            const double iter_ms = std::chrono::duration<double, std::milli>(iter_t1 - iter_t0).count();
            const double elapsed_ms = std::chrono::duration<double, std::milli>(iter_t1 - start_tp).count();
            double ebf = 2.5;
            if (use_d2_step) {
                if (d > inh_tt_d && iter_nodes >= 120000ULL) {
                    if (prev_step == 2 && d >= 6 && prev_iter_ms >= 0.5 && prev_iter_real) {
                        const double obs_ebf = std::clamp(iter_ms / std::max(0.5, prev_iter_ms), 3.2, 13.0);
                        ebf_2ply = (obs_ebf > ebf_2ply)
                            ? (0.30 * ebf_2ply + 0.70 * obs_ebf)
                            : (0.70 * ebf_2ply + 0.30 * obs_ebf);
                    }
                    last_real_mid_d_   = d;
                    last_real_mid_ms_  = iter_ms;
                    last_real_mid_ply_ = ply;
                    prev_iter_real     = true;
                } else {
                    prev_iter_real = false;
                }
            } else {
                ebf = (d <= 3 || prev_iter_ms < 0.5)
                    ? 2.5
                    : std::clamp(iter_ms / std::max(0.5, prev_iter_ms), 1.8, 3.8);
            }
            prev_iter_ms = iter_ms;

            best_res.best_move = iter_move;
            best_res.score = std::clamp(sc, -SCORE_MAX, SCORE_MAX);
            best_res.completed_depth = d;
            if (exact_eg && d >= empties) {
                best_res.exact_endgame = true;
                break;
            }

            if (d >= 2) {
                const int score_diff = std::abs(best_res.score - prev_score);
                const bool move_changed  = has_prev_iter && (iter_move != prev_move);
                const bool score_dropped = has_prev_iter && (best_res.score <= prev_score - 128);
                const bool score_osc     = has_prev_iter && (score_diff >= 160);
                const bool contested_pv  = (d >= 10 && iter_pv_share < 0.55 && elapsed_ms >= cur_soft_ms * 0.65);
                if (move_changed || score_dropped || score_osc || iter_asp_fail_low) {
                    stable_cnt = 0;
                    if (midgame_id && has_soft && d >= 10) {
                        const int sig_cnt = (move_changed ? 1 : 0) + ((score_dropped || iter_asp_fail_low) ? 1 : 0)
                                          + (score_osc ? 1 : 0) + (contested_pv ? 1 : 0);
                        if (sig_cnt > crisis_level) {
                            crisis_level = sig_cnt;
                            const double mult = (sig_cnt >= 2) ? 1.85 : 1.45;
                            const bool allow_hb = (d > inh_tt_d) && (move_changed || score_dropped);
                            maybe_extend_midgame_crisis(mult, allow_hb);
                        }
                    } else if (has_soft && !extended && (move_changed || score_dropped)) {
                        cur_soft_ms = std::min(hard_cap, cur_soft_ms * 1.45);
                        extended = true;
                    }
                } else if (contested_pv && midgame_id && has_soft) {
                    stable_cnt = 0;
                    if (crisis_level < 1) {
                        crisis_level = 1;
                        maybe_extend_midgame_crisis(1.40, false);
                    }
                } else if (score_diff <= 64) {
                    ++stable_cnt;
                } else {
                    stable_cnt = 0;
                }
            }
            last_dscore = has_prev_iter ? std::abs(best_res.score - prev_score) : 0;
            has_prev_iter = true;
            prev_move  = iter_move;
            prev_score = best_res.score;

            int next_d = d + 1;
            if (ladder_stages) {
                next_d = d + 2;
                const double warmup_cap_ms = (empties <= 20)
                    ? 6.0
                    : (empties == 21
                           ? 10.0
                           : (empties == 22
                                  ? 15.0
                                  : std::max(20.0, cur_soft_ms * 0.35)));
                if (d < warmup_depth && has_soft && elapsed_ms >= warmup_cap_ms) {
                    break;
                }
            } else if (use_d2_step) {
                if (has_soft) {
                    if (d < warmup_depth) {
                        const double eff_soft_ms = cur_soft_ms;
                        if (d >= 10 && stable_cnt >= 2 && elapsed_ms >= cur_soft_ms * 0.45 &&
                            (std::abs(best_res.score) >= 2560 ||
                             is_root_move_clear_gap(P, O, ply, best_res.best_move, best_res.score,
                                                    d, 192, mpc_lvl, cfg, main_eval, main_ts))) {
                            break;
                        }
                        if (elapsed_ms >= eff_soft_ms) {
                            break;
                        }
                        if (d >= 4) {
                            double eff_iter_ms = iter_ms;
                            if (d <= inh_tt_d && last_real_mid_d_ > 0 && last_real_mid_ms_ > 0.0) {
                                const double est_ms = std::clamp(
                                    last_real_mid_ms_ * std::pow(std::sqrt(ebf_2ply), static_cast<double>(d - last_real_mid_d_)),
                                    0.5, 400.0
                                );
                                eff_iter_ms = std::max(iter_ms, est_ms * 0.70);
                            }
                            const double pred_2ply = ebf_2ply * eff_iter_ms;
                            const double pred_coef = (cfg.tm_pred_2ply_coef != 0.85f)
                                ? static_cast<double>(cfg.tm_pred_2ply_coef) : 0.85;
                            if (elapsed_ms >= 0.35 * eff_soft_ms &&
                                (elapsed_ms + pred_coef * pred_2ply > eff_soft_ms ||
                                 (has_deadline && elapsed_ms + 1.20 * pred_2ply > cur_hard_ms))) {
                                break;
                            }
                            next_d = std::min(warmup_depth, d + 2);
                        } else {
                            next_d = std::min(warmup_depth, d + 2);
                        }
                    }
                } else {
                    next_d = d + 2;
                }
            } else {
                if (has_soft && !exact_eg && !wld_eg && !sel_eg && !ladder_stages && d < warmup_depth) {
                    double eff_soft_ms = cur_soft_ms;
                    if (d >= 8 && stable_cnt >= 2 && (iter_easy_move || std::abs(best_res.score) >= 2560)) {
                        eff_soft_ms = cur_soft_ms * 0.50;
                    }
                    if (elapsed_ms >= eff_soft_ms ||
                        (d >= 4 && (elapsed_ms + 0.50 * (ebf * iter_ms) > eff_soft_ms))) {
                        break;
                    }
                }
            }
            prev_step = next_d - d;
            d = next_d;
        }

        // E7-C: Edax 4.7 root.c L809-819 skip-level endgame ladder + 50% time borrowing on Exact
        if (ladder_stages && !best_res.exact_endgame && !stop_flag_.load(std::memory_order_relaxed)) {
            const bool has_eg_mpc = (cfg.mpc_enabled && mpc_ != nullptr &&
                                     mpc_->has_eg_entries() && empties <= MpcTable::kEgMpcMaxEmpties);
            if (cfg.eg_wld_first && has_eg_mpc && empties >= 23 && empties <= 28) {
                // E37-A2: WLD-first progressive selectivity + soft-budget-protected bounded margin decider for 23..28e
                std::vector<uint8_t> wld_tiers;
                if (empties >= 27) {
                    wld_tiers = {5, 4, 3};
                } else if (empties >= 25) {
                    wld_tiers = {5, 4, 3, 2};
                } else {
                    wld_tiers = {5, 3, 2, kLadderStageWld};
                }
                auto wld_kappa = [](uint8_t cur_lvl, uint8_t nxt_lvl) constexpr noexcept -> double {
                    if (cur_lvl == 5 && nxt_lvl == 4) return 1.80;
                    if (cur_lvl == 4 && nxt_lvl == 3) return 2.20;
                    if (cur_lvl == 5 && nxt_lvl == 3) return 2.80;
                    if (cur_lvl == 3 && nxt_lvl == 2) return 2.60;
                    if (cur_lvl == 2 && nxt_lvl == kLadderStageWld) return 2.60;
                    return 2.40;
                };
                const double kappa_scale = (cfg.eg_ladder_kappa_scale != 1.0f)
                    ? static_cast<double>(cfg.eg_ladder_kappa_scale) : 1.0;

                SearchConfig ladder_cfg = cfg;
                ladder_cfg.endgame_mpc_empties    = std::max(cfg.endgame_mpc_empties, empties);
                ladder_cfg.multi_stage_mpc        = true;
                ladder_cfg.endgame_exact_empties  = std::min(cfg.endgame_exact_empties, cfg.endgame_mpc_leaf_exact);

                bool have_wld = false;
                int cur_wld = 0;
                int prev_wld = 0;
                int wld_stable = 0;
                uint8_t best_proven_lvl = 5;
                double last_wld_dt_ms = 0.0;

                shared_in_ladder_.store(true, std::memory_order_relaxed);
                for (size_t si = 0; si < wld_tiers.size(); ++si) {
                    if (stop_flag_.load(std::memory_order_relaxed) ||
                        (has_deadline && std::chrono::steady_clock::now() >= deadline)) {
                        stop_flag_.store(true, std::memory_order_relaxed);
                        break;
                    }
                    shared_ladder_stage_.store(static_cast<int>(si), std::memory_order_relaxed);
                    const uint8_t st_lvl = wld_tiers[si];
                    const auto st_t0 = std::chrono::steady_clock::now();
                    int wld_c = 0;
                    int wld_mv = best_res.best_move;
                    int wld_sc = best_res.score;
                    const int guess_disc = have_wld ? (cur_wld * 2) : floor_div128(best_res.score);
                    const bool ok = probe_sel_eg_wld(
                        P, O, empties, ply, st_lvl, guess_disc, ladder_cfg,
                        main_eval, main_ts, wld_c, wld_mv, wld_sc, true
                    );
                    if (!ok || stop_flag_.load(std::memory_order_relaxed)) {
                        // Preserve partial draw-or-better proof if probe 1 succeeded before probe 2 aborted
                        if (wld_mv >= 0 && wld_mv < 64 && ((root_moves >> wld_mv) & 1ULL) &&
                            wld_mv != best_res.best_move) {
                            best_res.best_move = wld_mv;
                            best_res.score = std::clamp(wld_sc, -SCORE_MAX, SCORE_MAX);
                        }
                        break;
                    }
                    best_proven_lvl = st_lvl;
                    if (have_wld && wld_c == prev_wld) {
                        ++wld_stable;
                    } else {
                        wld_stable = 0;
                    }
                    prev_wld = wld_c;
                    cur_wld = wld_c;
                    have_wld = true;
                    if (wld_c >= 0 && wld_mv >= 0 && wld_mv < 64 && ((root_moves >> wld_mv) & 1ULL)) {
                        best_res.best_move = wld_mv;
                    }
                    best_res.score = std::clamp(wld_sc, -SCORE_MAX, SCORE_MAX);
                    best_res.completed_depth = empties;
                    best_res.exact_endgame = false;

                    const auto st_t1 = std::chrono::steady_clock::now();
                    last_wld_dt_ms = std::chrono::duration<double, std::milli>(st_t1 - st_t0).count();
                    if (si + 1 < wld_tiers.size()) {
                        const double elapsed_ms = std::chrono::duration<double, std::milli>(st_t1 - start_tp).count();
                        double t_soft_wld = cur_soft_ms * 0.60; // Protect clock for Phase C and 22..20e exact solve
                        if (cur_wld == -1 && (empties >= 27 ? (st_lvl <= 4) : (st_lvl <= 3))) {
                            t_soft_wld *= 0.70; // 0.42 * cur_soft_ms: shift earlier to Phase C min-loss search
                        } else if (cur_wld >= 0 && st_lvl <= 3 && wld_stable >= 2) {
                            t_soft_wld *= 0.85;
                        }
                        const double kappa = wld_kappa(st_lvl, wld_tiers[si + 1]) * kappa_scale;
                        if (has_soft && elapsed_ms + kappa * last_wld_dt_ms > t_soft_wld) {
                            break;
                        }
                    }
                }
                // Phase C: safe-gated bounded margin decider (skip draw to bank clock for 22->20e)
                if (have_wld && !stop_flag_.load(std::memory_order_relaxed)) {
                    const uint8_t ref_lvl = (best_proven_lvl == kLadderStageWld)
                        ? static_cast<uint8_t>(2) : best_proven_lvl;
                    const auto phc_now = std::chrono::steady_clock::now();
                    const double elapsed_ms = std::chrono::duration<double, std::milli>(phc_now - start_tp).count();
                    const auto soft_tp = start_tp + std::chrono::milliseconds(
                        std::max(1, static_cast<int>(std::lround(cur_soft_ms)))
                    );
                    if (cur_wld == +1) {
                        if (!has_soft ||
                            (elapsed_ms < cur_soft_ms * 0.78 &&
                             elapsed_ms + 0.75 * last_wld_dt_ms <= cur_soft_ms * 1.05)) {
                            (void)run_sel_eg_nws_bounded(
                                P, O, empties, ply, ref_lvl, ladder_cfg, main_eval, main_ts,
                                best_res.best_move, best_res.score, best_res.completed_depth,
                                true, 2, 64, true, false, 3, has_soft, soft_tp
                            );
                        }
                    } else if (cur_wld == -1) {
                        if (!has_soft || elapsed_ms < cur_soft_ms * 0.90) {
                            uint8_t lose_lvl = ref_lvl;
                            if (has_soft && elapsed_ms + last_wld_dt_ms > cur_soft_ms && lose_lvl < 4) {
                                lose_lvl = static_cast<uint8_t>(lose_lvl + 1);
                            }
                            (void)run_sel_eg_nws_bounded(
                                P, O, empties, ply, lose_lvl, ladder_cfg, main_eval, main_ts,
                                best_res.best_move, best_res.score, best_res.completed_depth,
                                true, -64, -2, false, true, 3, has_soft, soft_tp
                            );
                        }
                    }
                }
            } else {
            std::vector<uint8_t> stages = build_eg_ladder_stages(empties, has_eg_mpc, rem_for_sd);

            auto next_kappa = [&](uint8_t cur_lvl, uint8_t nxt_lvl) noexcept -> double {
                if (cur_lvl == 5 && nxt_lvl == 4) return 1.65;
                if (cur_lvl == 4 && nxt_lvl == 3) return 1.95;
                if (cur_lvl == 5 && nxt_lvl == 3) return 2.60;
                if (cur_lvl == 3 && nxt_lvl == 2) return 2.40;
                if (cur_lvl == 3 && nxt_lvl == kLadderStageWld) return 2.20;
                if (cur_lvl == 3 && nxt_lvl == kLadderStageExact) return 3.80;
                if (cur_lvl == 2 && nxt_lvl == kLadderStageWld) return (empties >= 23) ? static_cast<double>(cfg.eg_wld_23_24_kappa) : 1.80;
                if (cur_lvl == kLadderStageWld && nxt_lvl == kLadderStageExact) return 2.80;
                if (cur_lvl == 2 && nxt_lvl == 1) return 2.25;
                if (cur_lvl == 2 && nxt_lvl == kLadderStageExact) return 4.50;
                return 3.38;
            };

            SearchConfig ladder_cfg = cfg;
            ladder_cfg.endgame_mpc_empties    = std::max(cfg.endgame_mpc_empties, empties);
            ladder_cfg.multi_stage_mpc        = true;
            ladder_cfg.endgame_exact_empties  = std::min(cfg.endgame_exact_empties, cfg.endgame_mpc_leaf_exact);

            SearchConfig exact_cfg = cfg;
            exact_cfg.endgame_exact_empties = std::max(cfg.endgame_exact_empties, empties);

            int eg_prev_move  = best_res.best_move;
            int eg_prev_score = best_res.score;
            int eg_stable_cnt = 0;
            bool exact_borrowed = false;

            shared_in_ladder_.store(true, std::memory_order_relaxed);
            for (size_t si = 0; si < stages.size(); ++si) {
                if (stop_flag_.load(std::memory_order_relaxed) ||
                    (has_deadline && std::chrono::steady_clock::now() >= deadline)) {
                    stop_flag_.store(true, std::memory_order_relaxed);
                    break;
                }
                shared_ladder_stage_.store(static_cast<int>(si), std::memory_order_relaxed);
                const uint8_t st_lvl = stages[si];
                const auto st_t0 = std::chrono::steady_clock::now();
                bool ok = false;
                if (st_lvl == kLadderStageExact) {
                    // Edax root.c L816: borrow up to 50% of remaining game time when entering 100% Exact
                    if (has_deadline && !exact_borrowed &&
                        cfg.remaining_game_ms > cfg.time_limit_ms &&
                        can_borrow_exact(empties, rem_for_sd, cfg.eg_borrow_scale)) {
                        const double borrow_ms = exact_borrow_budget_ms(empties, rem_for_sd, hard_cap);
                        deadline = start_tp + std::chrono::milliseconds(
                            std::max(1, static_cast<int>(std::lround(borrow_ms)))
                        );
                        main_ts.abort.deadline = deadline;
                        exact_borrowed = true;
                    }
                    int iter_move = best_res.best_move;
                    int sc = search_root(P, O, empties, ply, 0, exact_cfg, main_eval, main_ts, iter_move, nullptr, best_res.score);
                    if (std::abs(sc) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                        // Partial proof commit: preserve proven winning/non-losing move on SCORE_ABORT
                        if (iter_move >= 0 && iter_move < 64 && ((root_moves >> iter_move) & 1ULL)) {
                            best_res.best_move = iter_move;
                        }
                        stop_flag_.store(true, std::memory_order_relaxed);
                        break;
                    }
                    best_res.best_move = iter_move;
                    best_res.score = std::clamp(sc, -SCORE_MAX, SCORE_MAX);
                    best_res.completed_depth = empties;
                    best_res.exact_endgame = true;
                    ok = true;
                } else if (st_lvl == kLadderStageWld) {
                    const uint8_t parity = compute_parity(P, O);
                    const int guess_disc = floor_div128(best_res.score);
                    auto run_wld_win = [&](int a_w, int b_w, int& out_mv) noexcept -> int {
                        return st
                            ? detail::solve_endgame_root_window_abort<true>(
                                  P, O, a_w, b_w, parity, empties, tt_, gen_, out_mv,
                                  main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get())
                            : detail::solve_endgame_root_window_abort<false>(
                                  P, O, a_w, b_w, parity, empties, tt_, gen_, out_mv,
                                  main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get());
                    };
                    if (guess_disc >= 0) {
                        int mv1 = best_res.best_move;
                        const int sc1 = run_wld_win(0, 1, mv1);
                        if (std::abs(sc1) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                            stop_flag_.store(true, std::memory_order_relaxed);
                            break;
                        }
                        if (sc1 >= 1) {
                            if (mv1 >= 0 && mv1 < 64 && ((root_moves >> mv1) & 1ULL)) best_res.best_move = mv1;
                            best_res.score = std::max(best_res.score, std::clamp(sc1 * SCORE_UNIT, SCORE_UNIT, SCORE_MAX));
                            best_res.completed_depth = empties;
                            ok = true;
                        } else {
                            int mv2 = best_res.best_move;
                            const int sc2 = run_wld_win(-1, 0, mv2);
                            if (std::abs(sc2) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                                stop_flag_.store(true, std::memory_order_relaxed);
                                break;
                            }
                            if (sc2 >= 0) {
                                if (mv2 >= 0 && mv2 < 64 && ((root_moves >> mv2) & 1ULL)) best_res.best_move = mv2;
                                best_res.score = 0;
                                best_res.completed_depth = empties;
                            } else {
                                best_res.score = std::min(best_res.score, std::clamp(sc2 * SCORE_UNIT, -SCORE_MAX, -SCORE_UNIT));
                            }
                            ok = true;
                        }
                    } else {
                        int mv1 = best_res.best_move;
                        const int sc1 = run_wld_win(-1, 0, mv1);
                        if (std::abs(sc1) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                            stop_flag_.store(true, std::memory_order_relaxed);
                            break;
                        }
                        if (sc1 <= -1) {
                            best_res.score = std::min(best_res.score, std::clamp(sc1 * SCORE_UNIT, -SCORE_MAX, -SCORE_UNIT));
                            ok = true;
                        } else {
                            if (mv1 >= 0 && mv1 < 64 && ((root_moves >> mv1) & 1ULL)) best_res.best_move = mv1;
                            int mv2 = best_res.best_move;
                            const int sc2 = run_wld_win(0, 1, mv2);
                            if (std::abs(sc2) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                                stop_flag_.store(true, std::memory_order_relaxed);
                                break;
                            }
                            if (sc2 >= 1) {
                                if (mv2 >= 0 && mv2 < 64 && ((root_moves >> mv2) & 1ULL)) best_res.best_move = mv2;
                                best_res.score = std::max(best_res.score, std::clamp(sc2 * SCORE_UNIT, SCORE_UNIT, SCORE_MAX));
                            } else {
                                best_res.score = 0;
                            }
                            best_res.completed_depth = empties;
                            ok = true;
                        }
                    }
                    best_res.exact_endgame = false;
                } else {
                    ok = run_sel_eg_nws(
                        P, O, empties, ply, st_lvl, ladder_cfg, main_eval, main_ts,
                        best_res.best_move, best_res.score, best_res.completed_depth, true
                    );
                    if (!ok || stop_flag_.load(std::memory_order_relaxed)) {
                        break;
                    }
                    best_res.exact_endgame = false;
                }
                const auto st_t1 = std::chrono::steady_clock::now();
                const double dt_s = std::chrono::duration<double, std::milli>(st_t1 - st_t0).count();

                if (si > 0) {
                    if (best_res.best_move == eg_prev_move && std::abs(best_res.score - eg_prev_score) <= 128) {
                        ++eg_stable_cnt;
                    } else {
                        eg_stable_cnt = 0;
                    }
                }
                eg_prev_move  = best_res.best_move;
                eg_prev_score = best_res.score;

                // Edax root.c L812-814: jump straight to 100% Exact on wipeout (if Exact is in stages), or skip intermediate MPC stages when exact-solvable
                if (st_lvl != kLadderStageExact && st_lvl != kLadderStageWld &&
                    si + 1 < stages.size() && stages[si + 1] != kLadderStageExact) {
                    if (std::abs(best_res.score) >= SCORE_MAX && stages.back() == kLadderStageExact) {
                        si = stages.size() - 2; // next loop iteration runs stages.back() == 0
                    } else if (st_lvl > 3 && can_borrow_exact(empties, rem_for_sd, cfg.eg_borrow_scale)) {
                        for (size_t k = si + 1; k + 1 < stages.size(); ++k) {
                            if (stages[k] == 3) {
                                si = k - 1;
                                break;
                            }
                        }
                    }
                }

                if (si + 1 < stages.size()) {
                    const uint8_t nxt_lvl = stages[si + 1];
                    const double elapsed_ms = std::chrono::duration<double, std::milli>(st_t1 - start_tp).count();
                    const double rem_after = std::max(0.0, static_cast<double>(rem_for_sd) - elapsed_ms);
                    const bool borrow_ok = can_borrow_exact(empties, rem_for_sd, cfg.eg_borrow_scale);
                    if (nxt_lvl == 0) {
                        // Direct jump to 100% Exact: disable 0.72 shrinkage and permit entry when borrow-solvable
                        const double min_rem_direct = (empties <= 18) ? 40.0
                            : ((empties == 19) ? 80.0 : 140.0);
                        if (borrow_ok && rem_after >= min_rem_direct) {
                            continue;
                        }
                        const double t_soft_eg = borrow_ok
                            ? std::max(cur_soft_ms, hard_cap * 0.85)
                            : cur_soft_ms;
                        const double kappa_scale = (cfg.eg_ladder_kappa_scale != 1.0f)
                            ? static_cast<double>(cfg.eg_ladder_kappa_scale) : 1.0;
                        const double kappa = next_kappa(st_lvl, 0) * kappa_scale;
                        if (elapsed_ms + kappa * dt_s > t_soft_eg) {
                            break;
                        }
                    } else {
                        double t_soft_eg = borrow_ok
                            ? std::max(cur_soft_ms, hard_cap * 0.85)
                            : cur_soft_ms;
                        if (st_lvl <= 3 && eg_stable_cnt >= 2) {
                            t_soft_eg *= 0.72;
                        }
                        const double kappa_scale = (cfg.eg_ladder_kappa_scale != 1.0f)
                            ? static_cast<double>(cfg.eg_ladder_kappa_scale) : 1.0;
                        const double kappa = next_kappa(st_lvl, nxt_lvl) * kappa_scale;
                        if (elapsed_ms + kappa * dt_s > t_soft_eg) {
                            break;
                        }
                    }
                }
            }
            }
        }

        const bool do_eg_safety = !ladder_stages && (has_deadline || has_soft) && (exact_eg || wld_eg) &&
                                  (empties >= 19) &&
                                  cfg.mpc_enabled && mpc_ != nullptr &&
                                  mpc_->has_eg_entries() &&
                                  empties <= MpcTable::kEgMpcMaxEmpties;
        bool eg_safety_stop = false;
        if (do_eg_safety && !best_res.exact_endgame && !stop_flag_.load(std::memory_order_relaxed)) {
            if (has_deadline && std::chrono::steady_clock::now() >= deadline) {
                stop_flag_.store(true, std::memory_order_relaxed);
            } else {
                SearchConfig safety_cfg = cfg;
                safety_cfg.endgame_mpc_empties = std::max(cfg.endgame_mpc_empties, empties);
                safety_cfg.endgame_exact_empties = std::min(cfg.endgame_exact_empties, cfg.endgame_mpc_leaf_exact);
                safety_cfg.multi_stage_mpc     = true;
                const bool s_ok = run_sel_eg_nws(
                    P, O, empties, ply, 4, safety_cfg, main_eval, main_ts,
                    best_res.best_move, best_res.score, best_res.completed_depth, true
                );
                if (s_ok && !stop_flag_.load(std::memory_order_relaxed)) {
                    const auto now_tp = std::chrono::steady_clock::now();
                    const double elapsed_ms = std::chrono::duration<double, std::milli>(now_tp - start_tp).count();
                    const double rem_hard_ms = has_deadline
                        ? std::chrono::duration<double, std::milli>(deadline - now_tp).count()
                        : 1e9;
                    if ((has_soft && elapsed_ms >= cur_soft_ms * 0.85) ||
                        (has_deadline && rem_hard_ms < 40.0)) {
                        eg_safety_stop = true;
                    }
                }
            }
        }

        if (!ladder_stages && !eg_safety_stop && exact_eg && !best_res.exact_endgame && !stop_flag_.load(std::memory_order_relaxed)) {
            if (has_deadline && std::chrono::steady_clock::now() >= deadline) {
                stop_flag_.store(true, std::memory_order_relaxed);
            } else {
                int iter_move = best_res.best_move;
                SearchConfig exact_cfg = cfg;
                exact_cfg.endgame_exact_empties = std::max(cfg.endgame_exact_empties, empties);
                int sc = search_root(P, O, empties, ply, 0, exact_cfg, main_eval, main_ts, iter_move, nullptr, best_res.score);
                if (std::abs(sc) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                    if (iter_move >= 0 && iter_move < 64 && ((root_moves >> iter_move) & 1ULL)) {
                        best_res.best_move = iter_move;
                    }
                    stop_flag_.store(true, std::memory_order_relaxed);
                } else {
                    best_res.best_move = iter_move;
                    best_res.score = std::clamp(sc, -SCORE_MAX, SCORE_MAX);
                    best_res.completed_depth = empties;
                    best_res.exact_endgame = true;
                }
            }
        } else if (!ladder_stages && !eg_safety_stop && !exact_eg) {
            bool wld_resolved = false;
            if (wld_eg && !stop_flag_.load(std::memory_order_relaxed)) {
                if (has_deadline && std::chrono::steady_clock::now() >= deadline) {
                    stop_flag_.store(true, std::memory_order_relaxed);
                } else {
                    const uint8_t parity = compute_parity(P, O);
                    if (best_res.score >= 0) {
                        int mv1 = best_res.best_move;
                        int sc1 = (cfg.num_threads <= 1)
                            ? detail::solve_endgame_root_window_abort<true>(
                                  P, O, 0, 1, parity, empties, tt_, gen_, mv1,
                                  main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get())
                            : detail::solve_endgame_root_window_abort<false>(
                                  P, O, 0, 1, parity, empties, tt_, gen_, mv1,
                                  main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get());
                        if (std::abs(sc1) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                            stop_flag_.store(true, std::memory_order_relaxed);
                        } else if (sc1 >= 1) {
                            if (mv1 >= 0 && mv1 < 64 && ((root_moves >> mv1) & 1ULL)) best_res.best_move = mv1;
                            best_res.score = std::clamp(sc1 * SCORE_UNIT, SCORE_UNIT, SCORE_MAX);
                            best_res.completed_depth = empties;
                            best_res.exact_endgame = false;
                            wld_resolved = true;
                        } else {
                            int mv2 = best_res.best_move;
                            int sc2 = (cfg.num_threads <= 1)
                                ? detail::solve_endgame_root_window_abort<true>(
                                      P, O, -1, 0, parity, empties, tt_, gen_, mv2,
                                      main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get())
                                : detail::solve_endgame_root_window_abort<false>(
                                      P, O, -1, 0, parity, empties, tt_, gen_, mv2,
                                      main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get());
                            if (std::abs(sc2) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                                stop_flag_.store(true, std::memory_order_relaxed);
                            } else if (sc2 >= 0) {
                                if (mv2 >= 0 && mv2 < 64 && ((root_moves >> mv2) & 1ULL)) best_res.best_move = mv2;
                                best_res.score = 0;
                                best_res.completed_depth = empties;
                                best_res.exact_endgame = false;
                                wld_resolved = true;
                            } else {
                                best_res.score = std::min(best_res.score, std::clamp(sc2 * SCORE_UNIT, -SCORE_MAX, -SCORE_UNIT));
                                best_res.exact_endgame = false;
                            }
                        }
                    } else {
                        int mv1 = best_res.best_move;
                        int sc1 = (cfg.num_threads <= 1)
                            ? detail::solve_endgame_root_window_abort<true>(
                                  P, O, -1, 0, parity, empties, tt_, gen_, mv1,
                                  main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get())
                            : detail::solve_endgame_root_window_abort<false>(
                                  P, O, -1, 0, parity, empties, tt_, gen_, mv1,
                                  main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get());
                        if (std::abs(sc1) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                            stop_flag_.store(true, std::memory_order_relaxed);
                        } else if (sc1 <= -1) {
                            best_res.score = std::min(best_res.score, std::clamp(sc1 * SCORE_UNIT, -SCORE_MAX, -SCORE_UNIT));
                            best_res.exact_endgame = false;
                        } else {
                            if (mv1 >= 0 && mv1 < 64 && ((root_moves >> mv1) & 1ULL)) best_res.best_move = mv1;
                            int mv2 = best_res.best_move;
                            int sc2 = (cfg.num_threads <= 1)
                                ? detail::solve_endgame_root_window_abort<true>(
                                      P, O, 0, 1, parity, empties, tt_, gen_, mv2,
                                      main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get())
                                : detail::solve_endgame_root_window_abort<false>(
                                      P, O, 0, 1, parity, empties, tt_, gen_, mv2,
                                      main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get());
                            if (std::abs(sc2) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                                stop_flag_.store(true, std::memory_order_relaxed);
                            } else if (sc2 >= 1) {
                                if (mv2 >= 0 && mv2 < 64 && ((root_moves >> mv2) & 1ULL)) best_res.best_move = mv2;
                                best_res.score = std::clamp(sc2 * SCORE_UNIT, SCORE_UNIT, SCORE_MAX);
                                best_res.completed_depth = empties;
                                best_res.exact_endgame = false;
                                wld_resolved = true;
                            } else {
                                best_res.score = 0;
                                best_res.completed_depth = empties;
                                best_res.exact_endgame = false;
                                wld_resolved = true;
                            }
                        }
                    }
                }
            }

            if (!wld_resolved && sel_eg && !stop_flag_.load(std::memory_order_relaxed)) {
                if (has_deadline && std::chrono::steady_clock::now() >= deadline) {
                    stop_flag_.store(true, std::memory_order_relaxed);
                } else if (cfg.multi_stage_mpc) {
                    const uint8_t target_lvl = (empties >= 28) ? 4 : ((empties >= 26) ? 3 : 2);
                    if (target_lvl < 4) {
                        if (run_sel_eg_nws(P, O, empties, ply, 4, cfg, main_eval, main_ts,
                                                  best_res.best_move, best_res.score, best_res.completed_depth, true)) {
                            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - start_tp).count();
                            if (!has_soft || elapsed_ms < cur_soft_ms) {
                                (void)run_sel_eg_nws(P, O, empties, ply, target_lvl, cfg, main_eval, main_ts,
                                                            best_res.best_move, best_res.score, best_res.completed_depth, true);
                            }
                        }
                    } else {
                        (void)run_sel_eg_nws(P, O, empties, ply, target_lvl, cfg, main_eval, main_ts,
                                                    best_res.best_move, best_res.score, best_res.completed_depth, true);
                    }
                    if (!stop_flag_.load(std::memory_order_relaxed)) {
                        best_res.exact_endgame = false;
                    }
                } else {
                    const uint8_t eg_mpc_lvl = (cfg.mpc_enabled && mpc_ != nullptr && cfg.mpc_level > 0u)
                        ? MpcTable::midgame_mpc_level_for_t(cfg.endgame_mpc_t) : 0u;
                    (void)run_sel_eg_nws(P, O, empties, ply, eg_mpc_lvl, cfg, main_eval, main_ts,
                                                best_res.best_move, best_res.score, best_res.completed_depth, true);
                    if (!stop_flag_.load(std::memory_order_relaxed)) {
                        best_res.exact_endgame = false;
                    }
                }
            }
        }

        stop_flag_.store(true, std::memory_order_relaxed);
        uint64_t total_nodes = main_ts.nodes;
        if (num_workers > 0) {
            std::unique_lock<std::mutex> lk(pool_mtx_);
            done_cv_.wait(lk, [&]() { return active_workers_ == 0; });
            for (uint64_t wn : worker_nodes_) {
                total_nodes += wn;
            }
        }
        best_res.nodes = total_nodes;
        return best_res;
    }

    // Safely trace a principal variation line through tt_ starting from `first_move`.
    DcrLeafInfo trace_pv_leaf(uint64_t root_P, uint64_t root_O, int root_ply,
                              int first_move, int max_steps, int eg_exact_empties) const noexcept {
        if (first_move < 0 || first_move >= 64) return DcrLeafInfo{};
        const uint64_t root_moves = bb::get_moves(root_P, root_O);
        if (((root_moves >> first_move) & 1ULL) == 0ULL) return DcrLeafInfo{};

        const uint64_t fl0 = bb::calc_flip(root_P, root_O, first_move);
        uint64_t cur_P = root_O ^ fl0;
        uint64_t cur_O = root_P ^ fl0 ^ (1ULL << first_move);
        int cur_ply = root_ply + 1;
        int sign = -1;

        for (int step = 1; step < max_steps; ) {
            const int empties = 64 - bb::popcount(cur_P | cur_O);
            if (empties <= 0 || empties <= eg_exact_empties) break;

            uint64_t moves = bb::get_moves(cur_P, cur_O);
            if (moves == 0ULL) {
                if (bb::get_moves(cur_O, cur_P) == 0ULL) break;
                std::swap(cur_P, cur_O);
                sign = -sign;
                moves = bb::get_moves(cur_P, cur_O);
                if (moves == 0ULL) break;
            }

            TTData td{};
            if (!tt_.probe(hash_board(cur_P, cur_O), td)) break;
            if (td.best_move >= 64 || ((moves >> td.best_move) & 1ULL) == 0ULL) break;

            const uint64_t fl = bb::calc_flip(cur_P, cur_O, td.best_move);
            const uint64_t nP = cur_O ^ fl;
            const uint64_t nO = cur_P ^ fl ^ (1ULL << td.best_move);
            cur_P = nP;
            cur_O = nO;
            sign = -sign;
            ++cur_ply;
            ++step;
        }

        if (bb::get_moves(cur_P, cur_O) == 0ULL && bb::get_moves(cur_O, cur_P) != 0ULL) {
            std::swap(cur_P, cur_O);
            sign = -sign;
        }
        return DcrLeafInfo{cur_P, cur_O, cur_ply, sign, true};
    }

    // DCR deep search with optional narrow-window PV2 probe and terminal PV1/PV2 leaf tracing.
    DcrSearchResult search_root_dcr_with_leaves(uint64_t P, uint64_t O, int ply,
                                                const SearchConfig& cfg, bool extract_pv2) {
        const SearchResult r = search(P, O, ply, cfg, nullptr);
        DcrSearchResult out{};
        out.best_move       = r.best_move;
        out.best_score      = r.score;
        out.completed_depth = r.completed_depth;
        out.nodes           = r.nodes;
        out.exact_endgame   = r.exact_endgame;

        if (r.exact_endgame || r.best_move < 0 || r.best_move >= 64) {
            return out;
        }

        const int pv_steps = std::max(1, r.completed_depth);
        out.pv1_leaf = trace_pv_leaf(P, O, ply, r.best_move, pv_steps, cfg.endgame_exact_empties);
        out.has_pv1_leaf = out.pv1_leaf.valid
                        && ((64 - bb::popcount(out.pv1_leaf.P | out.pv1_leaf.O)) > 0)
                        && (out.pv1_leaf.ply < 60);

        if (extract_pv2 && out.has_pv1_leaf && std::abs(r.score) <= 20 * SCORE_UNIT) {
            const uint64_t moves = bb::get_moves(P, O);
            if (bb::popcount(moves) >= 2) {
                const int lo = std::max(-SCORE_MAX, r.score - 768);
                const int hi = std::min(SCORE_MAX, r.score + 1);
                int alpha = lo - 1;
                int pv2_sq = MOVE_NONE;
                int pv2_sc = -SCORE_INF;
                const int c_depth = std::max(0, r.completed_depth - 1);
                const uint8_t mpc_lvl = resolve_midgame_mpc_level(cfg);

                Eval ev = base_eval_;
                ev.reset(P, O);
                detail::ThreadState ts{};
                ts.tid = 0;
                ts.nodes = 0;
                std::atomic<bool> never_stop{false};
                ts.abort = AbortGuard{&never_stop, false, {}, false};
                ts.clear_heuristics();
                if (cfg.use_corr_hist && main_corr_hist_) {
                    ts.corr_hist = main_corr_hist_.get();
                    ts.corr_scale_q8 = static_cast<int32_t>(std::lround(static_cast<double>(cfg.corr_hist_scale) * 256.0));
                }

                uint64_t rem = moves & ~(1ULL << r.best_move);
                while (rem) {
                    const int sq = bb::ctz(rem);
                    rem &= (rem - 1);
                    const uint64_t fl = bb::calc_flip_unchecked(P, O, sq);
                    const uint64_t cP = O ^ fl;
                    const uint64_t cO = P ^ fl ^ (1ULL << sq);
                    if constexpr (Eval::kIncremental) {
                        ev.make_move(P, O, sq, fl);
                    }
                    int sc = pvs(cP, cO, c_depth, -alpha - 1, -alpha, ply + 1, false, mpc_lvl, cfg, ev, ts);
                    if (std::abs(sc) < SCORE_ABORT) {
                        sc = -sc;
                        if (sc > alpha && sc < hi) {
                            int sc2 = pvs(cP, cO, c_depth, -hi, -alpha, ply + 1, true, mpc_lvl, cfg, ev, ts);
                            if (std::abs(sc2) < SCORE_ABORT) sc = -sc2;
                            else sc = SCORE_ABORT;
                        }
                    }
                    if constexpr (Eval::kIncremental) {
                        ev.unmake_move(P, O, sq, fl);
                    }
                    if (std::abs(sc) >= SCORE_ABORT) break;
                    if (sc > pv2_sc) {
                        pv2_sc = sc;
                        pv2_sq = sq;
                        if (pv2_sc > alpha) {
                            alpha = pv2_sc;
                        }
                        if (alpha >= hi) break;
                    }
                }
                out.nodes += ts.nodes;

                if (pv2_sq != MOVE_NONE) {
                    const int gap = r.score - pv2_sc;
                    if (gap >= 64 && gap <= 768) {
                        DcrLeafInfo l2 = trace_pv_leaf(P, O, ply, pv2_sq, pv_steps, cfg.endgame_exact_empties);
                        if (l2.valid
                            && ((64 - bb::popcount(l2.P | l2.O)) > 0)
                            && (l2.ply < 60)
                            && !(l2.P == out.pv1_leaf.P && l2.O == out.pv1_leaf.O)) {
                            out.has_pv2   = true;
                            out.pv2_move  = pv2_sq;
                            out.pv2_score = pv2_sc;
                            out.pv2_leaf  = l2;
                        }
                    }
                }
            }
        }
        return out;
    }

    // Clean d=4 MPC-OFF re-search (or exact endgame solve when empties <= eg_empties).
    int eval_leaf_d4_mpcoff(uint64_t P, uint64_t O, int ply, int eg_empties, uint64_t& out_nodes) {
        const int empties = 64 - bb::popcount(P | O);
        if (empties == 0) {
            out_nodes += 1ULL;
            return final_disc_diff(P, O) * SCORE_UNIT;
        }
        const uint64_t moves = bb::get_moves(P, O);
        if (moves == 0ULL) {
            if (bb::get_moves(O, P) == 0ULL) {
                out_nodes += 1ULL;
                return final_disc_diff(P, O) * SCORE_UNIT;
            }
            return -eval_leaf_d4_mpcoff(O, P, ply, eg_empties, out_nodes);
        }
        if (empties <= eg_empties) {
            bump_generation();
            int dummy_sq = MOVE_NONE;
            uint64_t eg_nodes = 0;
            const int eg_diff = solve_endgame_nws(P, O, tt_, gen_, dummy_sq, eg_nodes, 0);
            out_nodes += eg_nodes;
            return std::clamp(eg_diff * SCORE_UNIT, -SCORE_MAX, SCORE_MAX);
        }
        SearchConfig lcfg{};
        lcfg.max_depth             = 4;
        lcfg.endgame_exact_empties = eg_empties;
        lcfg.time_limit_ms         = 0;
        lcfg.num_threads           = 1;
        lcfg.mpc_enabled           = false;
        lcfg.mpc_level             = 0;
        const SearchResult lr = search(P, O, std::clamp(ply, 0, 59), lcfg, nullptr);
        out_nodes += lr.nodes;
        return std::clamp(lr.score, -SCORE_MAX, SCORE_MAX);
    }

    // Phase E19-B: Configurable-depth leaf re-evaluation (MPC-off when mpc_t <= 0,
    // or MPC at mpc_t > 0; exact endgame solve with EGMO when empties <= eg_empties).
    int eval_leaf_depth_mpcoff(uint64_t P, uint64_t O, int ply, int depth, int eg_empties,
                               uint64_t& out_nodes, float mpc_t = 0.0f) {
        const int empties = 64 - bb::popcount(P | O);
        if (empties == 0) {
            out_nodes += 1ULL;
            return final_disc_diff(P, O) * SCORE_UNIT;
        }
        const uint64_t moves = bb::get_moves(P, O);
        if (moves == 0ULL) {
            if (bb::get_moves(O, P) == 0ULL) {
                out_nodes += 1ULL;
                return final_disc_diff(P, O) * SCORE_UNIT;
            }
            return -eval_leaf_depth_mpcoff(O, P, ply, depth, eg_empties, out_nodes, mpc_t);
        }
        if (empties <= eg_empties) {
            bump_generation();
            int dummy_sq = MOVE_NONE;
            uint64_t eg_nodes = 0;
            const int eg_diff = solve_endgame_nws(P, O, tt_, gen_, dummy_sq, eg_nodes, 0, mo_eval_.get(), true);
            out_nodes += eg_nodes;
            return std::clamp(eg_diff * SCORE_UNIT, -SCORE_MAX, SCORE_MAX);
        }
        SearchConfig lcfg{};
        lcfg.max_depth             = std::max(1, depth);
        lcfg.endgame_exact_empties = eg_empties;
        lcfg.time_limit_ms         = 0;
        lcfg.num_threads           = 1;
        lcfg.mpc_enabled           = (mpc_ != nullptr && mpc_t > 0.0f);
        lcfg.mpc_t_base            = mpc_t;
        lcfg.mpc_level             = lcfg.mpc_enabled ? MpcTable::midgame_mpc_level_for_t(mpc_t) : 0u;
        lcfg.multi_stage_mpc       = lcfg.mpc_enabled;
        lcfg.disable_lmr           = true;
        const SearchResult lr = search(P, O, std::clamp(ply, 0, 59), lcfg, nullptr);
        out_nodes += lr.nodes;
        return std::clamp(lr.score, -SCORE_MAX, SCORE_MAX);
    }

private:
    [[gnu::noinline]]
    static bool abort_check_slow(const AbortGuard& ab) noexcept {
        if (ab.stop->load(std::memory_order_relaxed)) return true;
        if (ab.is_main && ab.has_deadline && std::chrono::steady_clock::now() >= ab.deadline) {
            ab.stop->store(true, std::memory_order_relaxed);
            return true;
        }
        return false;
    }

    __attribute__((always_inline))
    static inline bool check_abort_fast(const AbortGuard& ab, uint64_t nodes) noexcept {
        return __builtin_expect((nodes & 1023ULL) == 0ULL && ab.stop != nullptr, 0)
            ? abort_check_slow(ab)
            : false;
    }

    __attribute__((always_inline))
    inline bool tt_probe_fast(uint64_t key, TTData& out, bool single_thread) const noexcept {
        return single_thread ? tt_.probe_st(key, out) : tt_.probe(key, out);
    }

    void tt_store_fast(uint64_t key, uint8_t depth, bool is_exact, uint8_t mpc_level,
                       int16_t lo, int16_t hi, uint8_t move, uint8_t gen,
                       bool single_thread, uint8_t cost = 0) noexcept {
        if (single_thread) {
            tt_.store_st(key, depth, is_exact, mpc_level, lo, hi, move, gen, cost);
        } else {
            tt_.store(key, depth, is_exact, mpc_level, lo, hi, move, gen, cost);
        }
    }

    __attribute__((always_inline))
    inline bool pv_tt_probe_fast(uint64_t key, TTData& out, bool single_thread) const noexcept {
        return single_thread ? pv_tt_.probe_st(key, out) : pv_tt_.probe(key, out);
    }

    void pv_tt_store_fast(uint64_t key, uint8_t depth, bool is_exact, uint8_t mpc_level,
                          int16_t lo, int16_t hi, uint8_t move, uint8_t gen,
                          bool single_thread, uint8_t cost = 0) noexcept {
        if (single_thread) {
            pv_tt_.store_st(key, depth, is_exact, mpc_level, lo, hi, move, gen, cost);
        } else {
            pv_tt_.store(key, depth, is_exact, mpc_level, lo, hi, move, gen, cost);
        }
    }

    void ensure_workers(int num_workers) {
        if (static_cast<int>(workers_.size()) == num_workers) return;
        shutdown_pool();
        shutdown_ = false;
        worker_nodes_.assign(static_cast<size_t>(num_workers), 0ULL);
        workers_.reserve(static_cast<size_t>(num_workers));
        for (int w = 0; w < num_workers; ++w) {
            const int tid = w + 1;
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    void shutdown_pool() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(pool_mtx_);
            shutdown_ = true;
            stop_flag_.store(true, std::memory_order_relaxed);
            ++job_epoch_;
        }
        pool_cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
        worker_nodes_.clear();
    }

    bool run_sel_eg_nws(uint64_t P, uint64_t O, int empties, int ply, uint8_t use_lvl,
                        const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                        int& best_move_val, int& score_val, int& completed_depth_val,
                        bool is_main) noexcept {
        const uint64_t root_moves = bb::get_moves(P, O);
        int lo = -64;
        int hi = 64;
        bool have_lo = false;
        bool have_hi = false;
        int step = 2;
        const int guess_disc = std::clamp(floor_div128(score_val), -62, 62);
        const int tid_off = is_main ? 0 : ((ts.tid & 1) ? 2 : -2);
        int test = std::clamp(((guess_disc + tid_off) + 1) & ~1, -62, 64);
        int proven_move = best_move_val;

        while (lo < hi && !stop_flag_.load(std::memory_order_relaxed)) {
            const int test_u = test * SCORE_UNIT;
            int step_move = proven_move;
            const int sc = search_root_window(P, O, empties, test_u - 1, test_u, ply, use_lvl,
                                              cfg, eval, ts, step_move);
            if (std::abs(sc) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                if (is_main) {
                    if (have_lo && proven_move >= 0 && proven_move < 64 &&
                        ((root_moves >> proven_move) & 1ULL) &&
                        lo >= std::min(0, guess_disc)) {
                        best_move_val = proven_move;
                        score_val = std::clamp(lo * SCORE_UNIT, -SCORE_MAX, SCORE_MAX);
                    }
                    stop_flag_.store(true, std::memory_order_relaxed);
                }
                return false;
            }
            if (sc >= test_u) {
                const int new_lo = std::clamp((floor_div128(sc) + 1) & ~1, test, hi);
                lo = std::max(lo, new_lo);
                have_lo = true;
                if (step_move >= 0 && step_move < 64 && ((root_moves >> step_move) & 1ULL)) {
                    proven_move = step_move;
                }
            } else {
                const int sc_even = floor_div128(sc) & ~1;
                const int new_hi = std::clamp(std::min(test - 2, sc_even), lo, test - 2);
                hi = std::min(hi, new_hi);
                have_hi = true;
            }
            if (lo >= hi) break;
            if (have_lo && have_hi) {
                test = lo + (((hi - lo) / 2 + 1) & ~1);
                test = std::clamp(test, lo + 2, hi);
            } else if (have_lo) {
                test = std::min(hi, lo + step);
                step = std::min(step * 2, 16);
            } else {
                test = std::max(lo + 2, hi - step + 2);
                step = std::min(step * 2, 16);
            }
        }
        if (lo < hi) return false;
        if (is_main) {
            if (proven_move >= 0 && proven_move < 64 && ((root_moves >> proven_move) & 1ULL)) {
                best_move_val = proven_move;
            }
            completed_depth_val = empties;
        }
        score_val = std::clamp(lo * SCORE_UNIT, -SCORE_MAX, SCORE_MAX);
        return true;
    }

    bool run_sel_eg_nws_bounded(uint64_t P, uint64_t O, int empties, int ply, uint8_t use_lvl,
                                const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                                int& best_move_val, int& score_val, int& completed_depth_val,
                                bool is_main,
                                int lo_init, int hi_init,
                                bool init_have_lo, bool init_have_hi,
                                int max_probes,
                                bool use_soft_limit,
                                std::chrono::steady_clock::time_point soft_tp) noexcept {
        const uint64_t root_moves = bb::get_moves(P, O);
        int lo = lo_init;
        int hi = hi_init;
        bool have_lo = init_have_lo;
        bool have_hi = init_have_hi;
        int step = 2;
        const int guess_disc = std::clamp(floor_div128(score_val), -62, 62);
        const int tid_off = is_main ? 0 : ((ts.tid & 1) ? 2 : -2);
        int test = 0;
        if (init_have_lo && !init_have_hi) {
            const int raw = (guess_disc >= 4) ? ((guess_disc + 1) & ~1) : 4;
            test = std::clamp(raw + tid_off, std::min(hi, lo + 2), hi);
        } else if (!init_have_lo && init_have_hi) {
            const int raw = (guess_disc <= -2) ? ((guess_disc + 1) & ~1) : -2;
            test = std::clamp(raw + tid_off, std::min(hi, lo + 2), hi);
        } else {
            test = std::clamp(((guess_disc + tid_off) + 1) & ~1, std::min(hi, lo + 2), hi);
        }
        int proven_move = best_move_val;
        int probes_done = 0;
        bool stopped_cleanly = false;

        while (lo < hi && !stop_flag_.load(std::memory_order_relaxed)) {
            if (probes_done > 0) {
                if ((max_probes > 0 && probes_done >= max_probes) ||
                    (use_soft_limit && std::chrono::steady_clock::now() >= soft_tp)) {
                    stopped_cleanly = true;
                    break;
                }
            }
            const int test_u = test * SCORE_UNIT;
            int step_move = proven_move;
            const int sc = search_root_window(P, O, empties, test_u - 1, test_u, ply, use_lvl,
                                              cfg, eval, ts, step_move);
            ++probes_done;
            if (std::abs(sc) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                if (is_main) {
                    if (have_lo && proven_move >= 0 && proven_move < 64 &&
                        ((root_moves >> proven_move) & 1ULL) &&
                        lo >= std::min(0, guess_disc)) {
                        best_move_val = proven_move;
                        score_val = std::clamp(lo * SCORE_UNIT, -SCORE_MAX, SCORE_MAX);
                    }
                    stop_flag_.store(true, std::memory_order_relaxed);
                }
                return false;
            }
            if (sc >= test_u) {
                const int new_lo = std::clamp((floor_div128(sc) + 1) & ~1, test, hi);
                lo = std::max(lo, new_lo);
                have_lo = true;
                if (step_move >= 0 && step_move < 64 && ((root_moves >> step_move) & 1ULL)) {
                    proven_move = step_move;
                }
            } else {
                const int sc_even = floor_div128(sc) & ~1;
                const int new_hi = std::clamp(std::min(test - 2, sc_even), lo, test - 2);
                hi = std::min(hi, new_hi);
                have_hi = true;
            }
            if (lo >= hi) break;
            if (have_lo && have_hi) {
                test = lo + (((hi - lo) / 2 + 1) & ~1);
                test = std::clamp(test, lo + 2, hi);
            } else if (have_lo) {
                test = std::min(hi, lo + step);
                step = std::min(step * 2, 16);
            } else {
                test = std::max(lo + 2, hi - step + 2);
                step = std::min(step * 2, 16);
            }
        }
        if (stopped_cleanly) {
            if (is_main && have_lo && proven_move >= 0 && proven_move < 64 &&
                ((root_moves >> proven_move) & 1ULL)) {
                best_move_val = proven_move;
                score_val = std::clamp(lo * SCORE_UNIT, -SCORE_MAX, SCORE_MAX);
                completed_depth_val = empties;
            }
            return true;
        }
        if (lo < hi) return false;
        if (is_main) {
            if (proven_move >= 0 && proven_move < 64 && ((root_moves >> proven_move) & 1ULL)) {
                best_move_val = proven_move;
            }
            completed_depth_val = empties;
        }
        score_val = std::clamp(lo * SCORE_UNIT, -SCORE_MAX, SCORE_MAX);
        return true;
    }

    bool probe_sel_eg_wld(uint64_t P, uint64_t O, int empties, int ply, uint8_t use_lvl,
                          int guess_disc, const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                          int& out_wld_class, int& out_best_move, int& out_score_u,
                          bool is_main) noexcept {
        const uint64_t root_moves = bb::get_moves(P, O);
        if (use_lvl == kLadderStageWld) {
            const uint8_t parity = compute_parity(P, O);
            const bool st_solve = is_main && (cfg.num_threads <= 1);
            auto run_wld_win = [&](int a_w, int b_w, int& out_mv) noexcept -> int {
                return st_solve
                    ? detail::solve_endgame_root_window_abort<true>(
                          P, O, a_w, b_w, parity, empties, tt_, gen_, out_mv,
                          ts.nodes, ts.abort, ts.tid, ts.local_tt, mo_eval_.get())
                    : detail::solve_endgame_root_window_abort<false>(
                          P, O, a_w, b_w, parity, empties, tt_, gen_, out_mv,
                          ts.nodes, ts.abort, ts.tid, ts.local_tt, mo_eval_.get());
            };
            if (guess_disc >= 0) {
                int mv1 = out_best_move;
                const int sc1 = run_wld_win(0, 1, mv1);
                if (std::abs(sc1) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                    if (is_main) stop_flag_.store(true, std::memory_order_relaxed);
                    return false;
                }
                if (sc1 >= 1) {
                    out_wld_class = +1;
                    if (mv1 >= 0 && mv1 < 64 && ((root_moves >> mv1) & 1ULL)) out_best_move = mv1;
                    out_score_u = std::clamp(std::max(2 * SCORE_UNIT, sc1 * SCORE_UNIT), 2 * SCORE_UNIT, SCORE_MAX);
                    return true;
                }
                int mv2 = out_best_move;
                const int sc2 = run_wld_win(-1, 0, mv2);
                if (std::abs(sc2) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                    if (is_main) stop_flag_.store(true, std::memory_order_relaxed);
                    return false;
                }
                if (sc2 >= 0) {
                    out_wld_class = 0;
                    if (mv2 >= 0 && mv2 < 64 && ((root_moves >> mv2) & 1ULL)) out_best_move = mv2;
                    out_score_u = 0;
                } else {
                    out_wld_class = -1;
                    out_score_u = std::clamp(std::min(-2 * SCORE_UNIT, sc2 * SCORE_UNIT), -SCORE_MAX, -2 * SCORE_UNIT);
                }
                return true;
            } else {
                int mv1 = out_best_move;
                const int sc1 = run_wld_win(-1, 0, mv1);
                if (std::abs(sc1) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                    if (is_main) stop_flag_.store(true, std::memory_order_relaxed);
                    return false;
                }
                if (sc1 <= -1) {
                    out_wld_class = -1;
                    out_score_u = std::clamp(std::min(-2 * SCORE_UNIT, sc1 * SCORE_UNIT), -SCORE_MAX, -2 * SCORE_UNIT);
                    return true;
                }
                if (mv1 >= 0 && mv1 < 64 && ((root_moves >> mv1) & 1ULL)) out_best_move = mv1;
                int mv2 = out_best_move;
                const int sc2 = run_wld_win(0, 1, mv2);
                if (std::abs(sc2) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                    out_wld_class = 0;
                    out_score_u = 0;
                    if (is_main) stop_flag_.store(true, std::memory_order_relaxed);
                    return false;
                }
                if (sc2 >= 1) {
                    out_wld_class = +1;
                    if (mv2 >= 0 && mv2 < 64 && ((root_moves >> mv2) & 1ULL)) out_best_move = mv2;
                    out_score_u = std::clamp(std::max(2 * SCORE_UNIT, sc2 * SCORE_UNIT), 2 * SCORE_UNIT, SCORE_MAX);
                } else {
                    out_wld_class = 0;
                    out_score_u = 0;
                }
                return true;
            }
        }

        // E37-A2: MPC level (5, 4, 3, 2, 1): continuous +/-1.0 disc zero-windows [127, 128] / [-128, -127]
        constexpr int kWinA  =  SCORE_UNIT - 1;  // +127 (+0.992 discs) -> exact [0, 1]
        constexpr int kWinB  =  SCORE_UNIT;      // +128 (+1.000 discs)
        constexpr int kDrawA = -SCORE_UNIT;      // -128 (-1.000 discs) -> exact [-1, 0]
        constexpr int kDrawB = -SCORE_UNIT + 1;  // -127 (-0.992 discs)
        if (guess_disc >= 0) {
            int mv1 = out_best_move;
            const int sc1 = search_root_window(P, O, empties, kWinA, kWinB, ply, use_lvl, cfg, eval, ts, mv1);
            if (std::abs(sc1) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                if (is_main) stop_flag_.store(true, std::memory_order_relaxed);
                return false;
            }
            if (sc1 >= kWinB) {
                out_wld_class = +1;
                if (mv1 >= 0 && mv1 < 64 && ((root_moves >> mv1) & 1ULL)) out_best_move = mv1;
                out_score_u = std::clamp(std::max(2 * SCORE_UNIT, sc1), 2 * SCORE_UNIT, SCORE_MAX);
                return true;
            }
            int mv2 = out_best_move;
            const int sc2 = search_root_window(P, O, empties, kDrawA, kDrawB, ply, use_lvl, cfg, eval, ts, mv2);
            if (std::abs(sc2) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                if (is_main) stop_flag_.store(true, std::memory_order_relaxed);
                return false;
            }
            if (sc2 >= kDrawB) {
                out_wld_class = 0;
                if (mv2 >= 0 && mv2 < 64 && ((root_moves >> mv2) & 1ULL)) out_best_move = mv2;
                out_score_u = 0;
            } else {
                out_wld_class = -1;
                out_score_u = std::clamp(std::min(-2 * SCORE_UNIT, sc2), -SCORE_MAX, -2 * SCORE_UNIT);
            }
            return true;
        } else {
            int mv1 = out_best_move;
            const int sc1 = search_root_window(P, O, empties, kDrawA, kDrawB, ply, use_lvl, cfg, eval, ts, mv1);
            if (std::abs(sc1) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                if (is_main) stop_flag_.store(true, std::memory_order_relaxed);
                return false;
            }
            if (sc1 <= kDrawA) {
                out_wld_class = -1;
                out_score_u = std::clamp(std::min(-2 * SCORE_UNIT, sc1), -SCORE_MAX, -2 * SCORE_UNIT);
                return true;
            }
            if (mv1 >= 0 && mv1 < 64 && ((root_moves >> mv1) & 1ULL)) out_best_move = mv1;
            int mv2 = out_best_move;
            const int sc2 = search_root_window(P, O, empties, kWinA, kWinB, ply, use_lvl, cfg, eval, ts, mv2);
            if (std::abs(sc2) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                out_wld_class = 0;
                out_score_u = 0;
                if (is_main) stop_flag_.store(true, std::memory_order_relaxed);
                return false;
            }
            if (sc2 >= kWinB) {
                out_wld_class = +1;
                if (mv2 >= 0 && mv2 < 64 && ((root_moves >> mv2) & 1ULL)) out_best_move = mv2;
                out_score_u = std::clamp(std::max(2 * SCORE_UNIT, sc2), 2 * SCORE_UNIT, SCORE_MAX);
            } else {
                out_wld_class = 0;
                out_score_u = 0;
            }
            return true;
        }
    }

    void worker_loop(int tid) {
        uint64_t seen_epoch = 0;
        uint64_t seen_eval_epoch = 0;
        uint64_t seen_aux_epoch = 0;
        detail::ThreadState ts{};
        ts.tid = tid;
        Eval local_eval = [&]() {
            std::lock_guard<std::mutex> lk(pool_mtx_);
            seen_eval_epoch = eval_epoch_;
            seen_aux_epoch = aux_epoch_;
            return base_eval_;
        }();
        std::unique_ptr<LocalEndgameTT> local_tt;
        std::unique_ptr<detail::CorrectionHistory> local_corr_hist;

        while (true) {
            uint64_t P = 0, O = 0;
            int ply = 0;
            int target_depth = 0;
            SearchConfig cfg{};
            std::chrono::steady_clock::time_point deadline{};
            bool has_deadline = false;

            {
                std::unique_lock<std::mutex> lk(pool_mtx_);
                pool_cv_.wait(lk, [&]() { return shutdown_ || (job_epoch_ != seen_epoch); });
                if (shutdown_) return;
                seen_epoch = job_epoch_;
                if (seen_eval_epoch != eval_epoch_) {
                    local_eval = base_eval_;
                    seen_eval_epoch = eval_epoch_;
                }
                if (seen_aux_epoch != aux_epoch_) {
                    if (local_corr_hist) local_corr_hist->clear();
                    if (local_tt) local_tt->clear();
                    seen_aux_epoch = aux_epoch_;
                }
                P = job_P_;
                O = job_O_;
                ply = job_ply_;
                target_depth = job_target_depth_;
                cfg = job_cfg_;
                deadline = job_deadline_;
                has_deadline = job_has_deadline_;
            }

            local_eval.reset(P, O);
            ts.nodes = 0;
            ts.abort = AbortGuard{&stop_flag_, has_deadline, deadline, false};
            ts.clear_heuristics();
            if (cfg.use_corr_hist) {
                if (!local_corr_hist) local_corr_hist = std::make_unique<detail::CorrectionHistory>();
                ts.corr_hist = local_corr_hist.get();
                ts.corr_scale_q8 = static_cast<int32_t>(std::lround(static_cast<double>(cfg.corr_hist_scale) * 256.0));
            } else {
                ts.corr_hist = nullptr;
            }

            const uint8_t mpc_lvl = resolve_midgame_mpc_level(cfg);
            const int empties = 64 - bb::popcount(P | O);
            const bool has_soft = (cfg.soft_time_limit_ms > 0);
            const bool ladder_timed = cfg.endgame_ladder && (has_soft || has_deadline);
            const int rem_for_sd = (cfg.remaining_game_ms > 0)
                ? cfg.remaining_game_ms
                : std::max(cfg.time_limit_ms, cfg.soft_time_limit_ms * 6);
            const int ladder_start_empties = std::max(25, std::min(cfg.endgame_mpc_empties, MpcTable::kEgMpcMaxEmpties));
            const bool use_eg_ladder = ladder_timed && (empties <= ladder_start_empties);

            const int eff_exact_eg = use_eg_ladder
                ? 16
                : ((has_deadline && cfg.time_limit_ms < 100)
                       ? std::min(cfg.endgame_exact_empties, 19)
                       : cfg.endgame_exact_empties);
            const int eff_wld_eg = use_eg_ladder
                ? 0
                : ((has_deadline && cfg.time_limit_ms < 100)
                       ? std::min(cfg.endgame_wld_empties, 21)
                       : cfg.endgame_wld_empties);
            const bool exact_eg = (empties <= eff_exact_eg);
            const bool wld_eg   = (!ladder_timed && !exact_eg && eff_wld_eg > eff_exact_eg &&
                                   empties <= eff_wld_eg);
            const bool sel_eg   = (!ladder_timed && !exact_eg && cfg.mpc_enabled && mpc_ != nullptr &&
                                   cfg.endgame_mpc_empties > eff_exact_eg &&
                                   empties <= cfg.endgame_mpc_empties &&
                                   mpc_->has_eg_entries());
            const bool ladder_stages = use_eg_ladder && !exact_eg;
            if (cfg.use_local_tt && (exact_eg || wld_eg || sel_eg || ladder_stages || empties <= MpcTable::kEgMpcMaxEmpties)) {
                if (!local_tt) local_tt = std::make_unique<LocalEndgameTT>();
                ts.local_tt = local_tt.get();
            } else {
                ts.local_tt = nullptr;
            }
            const int sel_warmup_cap = (empties >= 27) ? 10 : 8;
            int warmup_depth = exact_eg
                ? ((empties <= 12) ? 0 : std::min(6, empties - 2))
                : (ladder_stages
                       ? ((empties <= 20)
                              ? std::min({cfg.max_depth, 8, std::max(1, empties - 2)})
                              : (empties == 21
                                     ? std::min(cfg.max_depth, 10)
                                     : (empties == 22
                                            ? std::min(cfg.max_depth, 12)
                                            : std::min(cfg.max_depth, 16))))
                       : (wld_eg ? std::min({cfg.max_depth, 8, std::max(1, empties - 2)})
                                 : (sel_eg ? std::min({cfg.max_depth, sel_warmup_cap, std::max(1, empties - 2)})
                                           : target_depth)));

            const int start_d = (ladder_stages && warmup_depth > 0) ? ((warmup_depth & 1) ? 1 : 2) : (1 + (tid & 1));
            const int step_d  = ladder_stages ? 2 : 1;
            int warmup_score = std::clamp<int>(local_eval.evaluate(P, O, ply).score, -SCORE_MAX, SCORE_MAX);
            for (int d = start_d; d <= warmup_depth; d += step_d) {
                if (stop_flag_.load(std::memory_order_relaxed) ||
                    (ladder_stages && shared_in_ladder_.load(std::memory_order_relaxed))) {
                    break;
                }
                int dummy_move = MOVE_NONE;
                int sc = search_root(P, O, d, ply, mpc_lvl, cfg, local_eval, ts, dummy_move);
                if (std::abs(sc) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                    break;
                }
                warmup_score = std::clamp(sc, -SCORE_MAX, SCORE_MAX);
            }
            if (ladder_stages && !stop_flag_.load(std::memory_order_relaxed)) {
                const bool has_eg_mpc = (cfg.mpc_enabled && mpc_ != nullptr &&
                                         mpc_->has_eg_entries() && empties <= MpcTable::kEgMpcMaxEmpties);
                if (cfg.eg_wld_first && has_eg_mpc && empties >= 23 && empties <= 28) {
                    std::vector<uint8_t> wld_tiers;
                    if (empties >= 27) {
                        wld_tiers = {5, 4, 3};
                    } else if (empties >= 25) {
                        wld_tiers = {5, 4, 3, 2};
                    } else {
                        wld_tiers = {5, 3, 2, kLadderStageWld};
                    }
                    SearchConfig ladder_cfg = cfg;
                    ladder_cfg.endgame_mpc_empties    = std::max(cfg.endgame_mpc_empties, empties);
                    ladder_cfg.multi_stage_mpc        = true;
                    ladder_cfg.endgame_exact_empties  = std::min(cfg.endgame_exact_empties, cfg.endgame_mpc_leaf_exact);

                    bool have_wld = false;
                    int cur_wld = 0;
                    uint8_t best_proven_lvl = 5;
                    for (size_t si = 0; si < wld_tiers.size(); ++si) {
                        if (stop_flag_.load(std::memory_order_relaxed)) break;
                        const int sh_si = shared_ladder_stage_.load(std::memory_order_relaxed);
                        if (sh_si > static_cast<int>(si)) {
                            si = static_cast<size_t>(sh_si);
                            if (si >= wld_tiers.size()) break;
                        }
                        const uint8_t st_lvl = wld_tiers[si];
                        int wld_c = 0;
                        int dummy_move = MOVE_NONE;
                        int wld_sc = warmup_score;
                        const int guess_disc = (tid & 1) ? -2 : 0;
                        if (!probe_sel_eg_wld(P, O, empties, ply, st_lvl, guess_disc, ladder_cfg,
                                              local_eval, ts, wld_c, dummy_move, wld_sc, false)) {
                            break;
                        }
                        have_wld = true;
                        cur_wld = wld_c;
                        best_proven_lvl = st_lvl;
                        warmup_score = wld_sc;
                    }
                    if (have_wld && cur_wld != 0 && !stop_flag_.load(std::memory_order_relaxed)) {
                        const uint8_t ref_lvl = (best_proven_lvl == kLadderStageWld)
                            ? static_cast<uint8_t>(2) : best_proven_lvl;
                        int dummy_move = MOVE_NONE;
                        int dummy_cd = 0;
                        const auto dummy_tp = std::chrono::steady_clock::time_point{};
                        if (cur_wld == +1) {
                            (void)run_sel_eg_nws_bounded(
                                P, O, empties, ply, ref_lvl, ladder_cfg, local_eval, ts,
                                dummy_move, warmup_score, dummy_cd, false,
                                2, 64, true, false, 3, false, dummy_tp
                            );
                        } else {
                            (void)run_sel_eg_nws_bounded(
                                P, O, empties, ply, ref_lvl, ladder_cfg, local_eval, ts,
                                dummy_move, warmup_score, dummy_cd, false,
                                -64, -2, false, true, 3, false, dummy_tp
                            );
                        }
                    }
                } else {
                std::vector<uint8_t> stages = build_eg_ladder_stages(empties, has_eg_mpc, rem_for_sd);
                SearchConfig ladder_cfg = cfg;
                ladder_cfg.endgame_mpc_empties    = std::max(cfg.endgame_mpc_empties, empties);
                ladder_cfg.multi_stage_mpc        = true;
                ladder_cfg.endgame_exact_empties  = std::min(cfg.endgame_exact_empties, cfg.endgame_mpc_leaf_exact);

                SearchConfig exact_cfg = cfg;
                exact_cfg.endgame_exact_empties = std::max(cfg.endgame_exact_empties, empties);

                for (size_t si = 0; si < stages.size(); ++si) {
                    if (stop_flag_.load(std::memory_order_relaxed)) break;
                    const int sh_si = shared_ladder_stage_.load(std::memory_order_relaxed);
                    if (sh_si > static_cast<int>(si)) {
                        si = static_cast<size_t>(sh_si);
                        if (si >= stages.size()) break;
                    }
                    const uint8_t st_lvl = stages[si];
                    int dummy_move = MOVE_NONE;
                    int dummy_cd   = 0;
                    if (st_lvl == kLadderStageExact) {
                        (void)search_root(P, O, empties, ply, 0, exact_cfg, local_eval, ts,
                                          dummy_move, nullptr, warmup_score);
                    } else if (st_lvl == kLadderStageWld) {
                        const uint8_t parity = compute_parity(P, O);
                        const int p1_a = (tid & 1) ? -1 : 0;
                        const int p1_b = (tid & 1) ? 0  : 1;
                        int dummy = MOVE_NONE;
                        int sc1 = detail::solve_endgame_root_window_abort<false>(
                            P, O, p1_a, p1_b, parity, empties, tt_, gen_, dummy,
                            ts.nodes, ts.abort, tid, ts.local_tt, mo_eval_.get()
                        );
                        if (std::abs(sc1) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                            break;
                        }
                        if ((tid & 1) == 0 && sc1 <= 0) {
                            (void)detail::solve_endgame_root_window_abort<false>(
                                P, O, -1, 0, parity, empties, tt_, gen_, dummy,
                                ts.nodes, ts.abort, tid, ts.local_tt, mo_eval_.get()
                            );
                        } else if ((tid & 1) != 0 && sc1 >= 0) {
                            (void)detail::solve_endgame_root_window_abort<false>(
                                P, O, 0, 1, parity, empties, tt_, gen_, dummy,
                                ts.nodes, ts.abort, tid, ts.local_tt, mo_eval_.get()
                            );
                        }
                    } else {
                        if (!run_sel_eg_nws(P, O, empties, ply, st_lvl, ladder_cfg, local_eval, ts,
                                                   dummy_move, warmup_score, dummy_cd, false)) {
                            break;
                        }
                        if (si + 1 < stages.size() && stages[si + 1] != kLadderStageExact) {
                            if (std::abs(warmup_score) >= SCORE_MAX && stages.back() == kLadderStageExact) {
                                si = stages.size() - 2;
                            } else if (st_lvl > 3 && can_borrow_exact(empties, rem_for_sd, cfg.eg_borrow_scale)) {
                                for (size_t k = si + 1; k + 1 < stages.size(); ++k) {
                                    if (stages[k] == 3) {
                                        si = k - 1;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                }
            }
            const bool do_eg_safety = !ladder_stages && (has_deadline || has_soft) && (exact_eg || wld_eg) &&
                                      (empties >= 19) &&
                                      cfg.mpc_enabled && mpc_ != nullptr &&
                                      mpc_->has_eg_entries() &&
                                      empties <= MpcTable::kEgMpcMaxEmpties;
            if (do_eg_safety && !stop_flag_.load(std::memory_order_relaxed)) {
                SearchConfig safety_cfg = cfg;
                safety_cfg.endgame_mpc_empties = std::max(cfg.endgame_mpc_empties, empties);
                safety_cfg.endgame_exact_empties = std::min(cfg.endgame_exact_empties, cfg.endgame_mpc_leaf_exact);
                safety_cfg.multi_stage_mpc     = true;
                int dummy_move = MOVE_NONE;
                int dummy_cd   = 0;
                (void)run_sel_eg_nws(P, O, empties, ply, 4, safety_cfg, local_eval, ts,
                                            dummy_move, warmup_score, dummy_cd, false);
            }
            if (!ladder_stages && exact_eg && !stop_flag_.load(std::memory_order_relaxed)) {
                int dummy_move = MOVE_NONE;
                SearchConfig exact_cfg = cfg;
                exact_cfg.endgame_exact_empties = std::max(cfg.endgame_exact_empties, empties);
                (void)search_root(P, O, empties, ply, 0, exact_cfg, local_eval, ts,
                                  dummy_move, nullptr, warmup_score);
            } else if (!ladder_stages && !exact_eg && !stop_flag_.load(std::memory_order_relaxed)) {
                bool wld_done = false;
                if (wld_eg) {
                    const uint8_t parity = compute_parity(P, O);
                    const int p1_a = (tid & 1) ? -1 : 0;
                    const int p1_b = (tid & 1) ? 0  : 1;
                    int dummy = MOVE_NONE;
                    int sc1 = detail::solve_endgame_root_window_abort(
                        P, O, p1_a, p1_b, parity, empties, tt_, gen_, dummy,
                        ts.nodes, ts.abort, tid, ts.local_tt, mo_eval_.get()
                    );
                    if (std::abs(sc1) < SCORE_ABORT && !stop_flag_.load(std::memory_order_relaxed)) {
                        if ((tid & 1) == 0 && sc1 <= 0) {
                            int sc2 = detail::solve_endgame_root_window_abort(
                                P, O, -1, 0, parity, empties, tt_, gen_, dummy,
                                ts.nodes, ts.abort, tid, ts.local_tt, mo_eval_.get()
                            );
                            if (std::abs(sc2) < SCORE_ABORT && sc2 >= 0) wld_done = true;
                        } else if ((tid & 1) != 0 && sc1 >= 0) {
                            int sc2 = detail::solve_endgame_root_window_abort(
                                P, O, 0, 1, parity, empties, tt_, gen_, dummy,
                                ts.nodes, ts.abort, tid, ts.local_tt, mo_eval_.get()
                            );
                            if (std::abs(sc2) < SCORE_ABORT) wld_done = true;
                        } else if (((tid & 1) == 0 && sc1 >= 1) || ((tid & 1) != 0 && sc1 <= -1)) {
                            wld_done = ((tid & 1) == 0 && sc1 >= 1);
                        }
                    }
                }
                if (!wld_done && sel_eg && !stop_flag_.load(std::memory_order_relaxed)) {
                    int dummy_move = MOVE_NONE;
                    int dummy_cd   = 0;
                    if (cfg.multi_stage_mpc) {
                        const uint8_t target_lvl = (empties >= 28) ? 4 : ((empties >= 26) ? 3 : 2);
                        if (target_lvl < 4) {
                            if (run_sel_eg_nws(P, O, empties, ply, 4, cfg, local_eval, ts,
                                                      dummy_move, warmup_score, dummy_cd, false) &&
                                !stop_flag_.load(std::memory_order_relaxed)) {
                                (void)run_sel_eg_nws(P, O, empties, ply, target_lvl, cfg, local_eval, ts,
                                                            dummy_move, warmup_score, dummy_cd, false);
                            }
                        } else {
                            (void)run_sel_eg_nws(P, O, empties, ply, target_lvl, cfg, local_eval, ts,
                                                        dummy_move, warmup_score, dummy_cd, false);
                        }
                    } else {
                        const uint8_t eg_mpc_lvl = (cfg.mpc_enabled && mpc_ != nullptr && cfg.mpc_level > 0u)
                            ? MpcTable::midgame_mpc_level_for_t(cfg.endgame_mpc_t) : 0u;
                        (void)run_sel_eg_nws(P, O, empties, ply, eg_mpc_lvl, cfg, local_eval, ts,
                                                    dummy_move, warmup_score, dummy_cd, false);
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lk(pool_mtx_);
                worker_nodes_[static_cast<size_t>(tid - 1)] = ts.nodes;
                if (--active_workers_ == 0) {
                    done_cv_.notify_one();
                }
            }
        }
    }

    // E13-C: MPC fail-hard-proof clear-gap verification at depth max(6, d - 4).
    // Returns true iff every legal root move other than best_sq fails low below (best_score - gap_units).
    bool is_root_move_clear_gap(uint64_t P, uint64_t O, int ply, int best_sq, int best_score,
                                int d, int gap_units, uint8_t mpc_lvl,
                                const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts) noexcept {
        uint64_t moves = bb::get_moves(P, O);
        if (best_sq < 0 || best_sq >= 64 || ((moves >> best_sq) & 1ULL) == 0ULL) return false;
        moves &= ~(1ULL << best_sq);
        if (moves == 0ULL) return true;
        const int ver_d = std::max(6, d - 4);
        const int thr = std::clamp(best_score - gap_units, -SCORE_MAX + 1, SCORE_MAX);
        const bb::FlipContextHybrid fctx(P, O);
        uint64_t m = moves;
        while (m) {
            const int sq = bb::ctz(m);
            m &= (m - 1);
            const uint64_t fl = fctx.calc_flip_unchecked(sq);
            const uint64_t cP = O ^ fl;
            if (cP == 0ULL) return false;
            const uint64_t cO = P ^ fl ^ (1ULL << sq);
            if constexpr (Eval::kIncremental) {
                eval.make_move(P, O, sq, fl);
            }
            const int sc = pvs(cP, cO, ver_d - 1, -thr, -thr + 1, ply + 1, false,
                               mpc_lvl, cfg, eval, ts, static_cast<uint8_t>(sq));
            if constexpr (Eval::kIncremental) {
                eval.unmake_move(P, O, sq, fl);
            }
            if (std::abs(sc) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                return false;
            }
            if (-sc >= thr) {
                return false;
            }
        }
        return true;
    }

    int search_root(uint64_t P, uint64_t O, int depth, int ply, uint8_t mpc_lvl,
                    const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                    int& out_best_move, bool* out_easy_move = nullptr,
                    int guess_score_hint = SCORE_INF,
                    double* out_pv_node_share = nullptr) noexcept {
        return search_root_window(P, O, depth, -SCORE_INF, SCORE_INF, ply, mpc_lvl, cfg,
                                  eval, ts, out_best_move, out_easy_move, guess_score_hint,
                                  out_pv_node_share);
    }

    int search_root_window(uint64_t P, uint64_t O, int depth, int alpha_in, int beta_in,
                           int ply, uint8_t mpc_lvl,
                           const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                           int& out_best_move, bool* out_easy_move = nullptr,
                           int guess_score_hint = SCORE_INF,
                           double* out_pv_node_share = nullptr) noexcept {
        const int empties = 64 - bb::popcount(P | O);
        const bool st = (cfg.num_threads <= 1);
        if (mpc_lvl == 0 && empties <= cfg.endgame_exact_empties && depth >= empties) {
            const uint8_t parity = compute_parity(P, O);
            const uint64_t root_moves = bb::get_moves(P, O);
            if (alpha_in > -SCORE_MAX || beta_in < SCORE_MAX) {
                int a_eg = std::clamp(floor_div128(alpha_in), -64, 64);
                int b_eg = std::clamp(ceil_div128(beta_in), -64, 64);
                if (a_eg >= b_eg) b_eg = a_eg + 1;
                int win_move = out_best_move;
                const int sc = (cfg.num_threads <= 1)
                    ? detail::solve_endgame_root_window_abort<true>(
                          P, O, a_eg, b_eg, parity, empties, tt_, gen_, win_move,
                          ts.nodes, ts.abort, ts.tid, ts.local_tt, mo_eval_.get())
                    : detail::solve_endgame_root_window_abort<false>(
                          P, O, a_eg, b_eg, parity, empties, tt_, gen_, win_move,
                          ts.nodes, ts.abort, ts.tid, ts.local_tt, mo_eval_.get());
                if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
                if ((sc > a_eg || out_best_move == MOVE_NONE) &&
                    win_move >= 0 && win_move < 64 && ((root_moves >> win_move) & 1ULL)) {
                    out_best_move = win_move;
                }
                return std::clamp(sc * SCORE_UNIT, -SCORE_MAX, SCORE_MAX);
            }
            int lo = -64;
            int hi = 64;
            int best_m = out_best_move;
            bool have_lo = false;
            bool have_hi = false;

            TTData td{};
            const bool has_td = tt_probe_fast(hash_board(P, O), td, st);
            if (has_td && td.is_exact && td.mpc_level == 0 && td.depth >= empties) {
                if (td.score_lo >= -64 && td.score_lo <= 64) {
                    lo = std::max(lo, (static_cast<int>(td.score_lo) + 1) & ~1);
                    have_lo = true;
                    if (td.best_move < 64 && ((root_moves >> td.best_move) & 1ULL)) {
                        best_m = static_cast<int>(td.best_move);
                    }
                }
                if (td.score_hi >= -64 && td.score_hi <= 64) {
                    hi = std::min(hi, static_cast<int>(td.score_hi) & ~1);
                    have_hi = true;
                }
                if (lo >= hi) {
                    if (lo == hi && best_m >= 0 && best_m < 64 && ((root_moves >> best_m) & 1ULL)) {
                        out_best_move = best_m;
                        return lo * SCORE_UNIT;
                    }
                    lo = -64;
                    hi = 64;
                    have_lo = false;
                    have_hi = false;
                }
            }

            int guess_disc = 0;
            if (std::abs(guess_score_hint) <= SCORE_MAX) {
                guess_disc = floor_div128(guess_score_hint);
            } else if (has_td) {
                if (td.is_exact && td.score_lo >= -64 && td.score_lo <= 64) {
                    guess_disc = td.score_lo;
                } else if (!td.is_exact && td.score_lo >= -SCORE_MAX && td.score_lo <= SCORE_MAX) {
                    guess_disc = floor_div128(td.score_lo);
                }
            }
            guess_disc = std::clamp(guess_disc, lo, hi);

            int step = 2;
            const int tid_off = (ts.tid == 0) ? 0 : ((ts.tid == 1) ? 2 : ((ts.tid == 2) ? -2 : 4));
            int test = (empties >= 20 && ts.abort.has_deadline && std::abs(guess_disc) <= 4)
                ? (((guess_disc >= 0) ? 2 : 0) + tid_off)
                : std::clamp(((guess_disc + tid_off) + 1) & ~1, -62, 64);
            if (lo < hi) {
                if ((test & 1) != 0) ++test;
                test = std::clamp(test, lo + 2, hi);
            }
            while (lo < hi) {
                int step_move = MOVE_NONE;
                int sc = (cfg.num_threads <= 1)
                    ? detail::solve_endgame_root_window_abort<true>(
                          P, O, test - 1, test, parity, empties, tt_, gen_, step_move,
                          ts.nodes, ts.abort, ts.tid, ts.local_tt, mo_eval_.get())
                    : detail::solve_endgame_root_window_abort<false>(
                          P, O, test - 1, test, parity, empties, tt_, gen_, step_move,
                          ts.nodes, ts.abort, ts.tid, ts.local_tt, mo_eval_.get());
                if (std::abs(sc) >= SCORE_ABORT) {
                    if (best_m >= 0 && best_m < 64 && ((root_moves >> best_m) & 1ULL) &&
                        ((have_lo && (lo >= 2 || (lo >= 0 && guess_disc <= 2))) || out_best_move == MOVE_NONE)) {
                        out_best_move = best_m;
                    }
                    return SCORE_ABORT;
                }
                if (sc >= test) {
                    best_m = step_move;
                    int even_sc = (sc & 1) ? (sc + 1) : sc;
                    lo = std::min(hi, std::max(lo, std::max(test, even_sc)));
                    have_lo = true;
                } else {
                    int even_sc = (sc & 1) ? (sc - 1) : sc;
                    hi = std::max(lo, std::min(hi, std::min(test - 2, even_sc)));
                    have_hi = true;
                }
                if (lo < hi) {
                    if (!have_hi) {
                        test = std::min(hi, lo + step);
                        step = std::min(step * 2, 32);
                    } else if (!have_lo) {
                        test = std::max(lo + 2, hi - step + 2);
                        step = std::min(step * 2, 32);
                    } else {
                        int half = (hi - lo) / 2;
                        test = lo + ((half + 1) & ~1);
                        if (test <= lo) test = lo + 2;
                    }
                    if ((test & 1) != 0) ++test;
                    test = std::clamp(test, lo + 2, hi);
                }
            }
            if (best_m < 0 || best_m >= 64) {
                const uint64_t rm = bb::get_moves(P, O);
                if (rm != 0ULL) best_m = bb::ctz(rm);
            }
            if (best_m >= 0 && best_m < 64) out_best_move = best_m;
            return lo * SCORE_UNIT;
        }

        const uint64_t nodes_before = ts.nodes;
        uint64_t moves = bb::get_moves(P, O);
        const uint64_t key = hash_board(P, O);
        TTData td{};
        uint8_t tt_m1 = MOVE_NONE;
        uint8_t tt_m2 = MOVE_NONE;
        if (depth >= 2 && pv_tt_probe_fast(key, td, st)) {
            tt_m1 = td.best_move;
            tt_m2 = td.second_move;
        }
        if (tt_probe_fast(key, td, st)) {
            if (tt_m1 == MOVE_NONE) {
                tt_m1 = td.best_move;
                tt_m2 = td.second_move;
            } else if (tt_m2 == MOVE_NONE) {
                if (td.best_move < 64 && td.best_move != tt_m1) {
                    tt_m2 = td.best_move;
                } else if (td.second_move < 64 && td.second_move != tt_m1) {
                    tt_m2 = td.second_move;
                }
            }
        }

        [[maybe_unused]] detail::pre_inv_state_t<Eval> root_mo_st{};
        if constexpr (detail::has_reg_diff_v<Eval>) {
            if (depth >= 4) {
                eval.prepare_d1_state(root_mo_st);
            }
        }

        struct OrderedMove {
            uint64_t cP;
            uint64_t cO;
            uint64_t fl;
            int order_score;
            uint8_t sq;
        };
        OrderedMove list[MAX_MOVES];
        int n = 0;
        uint64_t m = moves;
        while (m) {
            int sq = bb::ctz(m);
            m &= (m - 1);
            uint64_t fl = bb::calc_flip_unchecked(P, O, sq);
            uint64_t cP = O ^ fl;
            uint64_t cO = P ^ fl ^ (1ULL << sq);
            int ord;
            if (sq == tt_m1) {
                ord = 1 << 30;
            } else if (sq == tt_m2) {
                ord = 1 << 29;
            } else {
                const uint64_t c_moves = bb::get_moves(cP, cO);
                const int opp_wmob = bb::popcount(c_moves) + bb::popcount_corners(c_moves);
                const int opp_wpot = bb::get_weighted_potential_mobility(cP, cO);
                const int kc_bonus = (sq == ts.killers[ply & 63][0]) ? 48
                                   : ((sq == ts.killers[ply & 63][1]) ? 32 : 0);
                const int base = ts.history[ply & 1][sq] + detail::STATIC_SQ_BONUS[sq]
                               - opp_wmob * 24 - opp_wpot * 12 + kc_bonus;
                if (depth >= 4) {
                    int child_eval;
                    if constexpr (detail::has_mo_delta_v<Eval>) {
                        child_eval = eval.eval_mo_delta_neon(root_mo_st, sq, fl, ply + 1);
                    } else if constexpr (detail::has_reg_diff_v<Eval>) {
                        child_eval = eval.eval_linear64_delta_neon(root_mo_st, sq, fl, ply + 1);
                    } else {
                        child_eval = eval.evaluate_stateless_fast(cP, cO, ply + 1).score;
                    }
                    ord = -child_eval + (base >> 2);
                } else {
                    ord = base;
                }
                if (ts.tid > 0) {
                    ord += ((sq * 5 + ts.tid * 11) & 15);
                }
            }
            list[n++] = OrderedMove{cP, cO, fl, ord, static_cast<uint8_t>(sq)};
        }

        if (n == 0) return eval.evaluate(P, O, ply).score;

        const int a0 = alpha_in;
        const int b0 = beta_in;
        int alpha = alpha_in;
        const int beta = beta_in;
        int best = -SCORE_INF;
        int second_best = -SCORE_INF;
        uint8_t best_sq = MOVE_NONE;
        bool beta_cut = false;
        uint64_t move0_nodes = 0ULL;

        const bool root_eg_mo3_avail  = (mo_eval_ != nullptr && mo_eval_->loaded && mo_eval_->is_v3());
        const bool root_mid_mo3_avail = (mid_mo_eval_ != nullptr && mid_mo_eval_->is_valid());
        const bool root_has_mo3 = (depth >= 5) && ((depth >= empties) ? root_eg_mo3_avail : root_mid_mo3_avail);
        eval::EndgameMoEval::MoState3 root_inv_mo3{};
        if (root_has_mo3) {
            root_inv_mo3 = eval::EndgameMoEval::invert_v3(eval::EndgameMoEval::init_state_v3(P, O));
        }

        for (int i = 0; i < n; ++i) {
            int best_idx = i;
            for (int j = i + 1; j < n; ++j) {
                if (list[j].order_score > list[best_idx].order_score) {
                    best_idx = j;
                }
            }
            if (best_idx != i) std::swap(list[i], list[best_idx]);

            const auto& mv = list[i];
            eval::EndgameMoEval::MoState3 root_child_mo3{};
            const eval::EndgameMoEval::MoState3* root_child_mo3_ptr = nullptr;
            if (root_has_mo3) {
                root_child_mo3 = eval::EndgameMoEval::step_from_inv_v3(root_inv_mo3, mv.sq, mv.fl);
                root_child_mo3_ptr = &root_child_mo3;
            }
            if constexpr (Eval::kIncremental) {
                eval.make_move(P, O, mv.sq, mv.fl);
            }
            int sc;
            if (i == 0) {
                const bool root_is_pv = (beta > alpha + 1);
                const uint64_t n0_before = ts.nodes;
                sc = pvs(mv.cP, mv.cO, depth - 1, -beta, -alpha, ply + 1, root_is_pv, mpc_lvl, cfg, eval, ts,
                         mv.sq, ~0ULL, 0, 0.0f, 0ULL, root_child_mo3_ptr, !root_is_pv);
                move0_nodes = ts.nodes - n0_before;
                if (std::abs(sc) < SCORE_ABORT) sc = -sc;
            } else {
                sc = pvs(mv.cP, mv.cO, depth - 1, -alpha - 1, -alpha, ply + 1, false, mpc_lvl, cfg, eval, ts,
                         mv.sq, ~0ULL, 0, 0.0f, 0ULL, root_child_mo3_ptr, true);
                if (std::abs(sc) < SCORE_ABORT) {
                    sc = -sc;
                    if (sc > alpha && sc < beta) {
                        sc = pvs(mv.cP, mv.cO, depth - 1, -beta, -alpha, ply + 1, true, mpc_lvl, cfg, eval, ts,
                                 mv.sq, ~0ULL, 0, 0.0f, 0ULL, root_child_mo3_ptr, false);
                        if (std::abs(sc) < SCORE_ABORT) sc = -sc;
                    }
                }
            }
            if constexpr (Eval::kIncremental) {
                eval.unmake_move(P, O, mv.sq, mv.fl);
            }
            if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;

            if (sc > best) {
                if (best > second_best) second_best = best;
                best = sc;
                best_sq = mv.sq;
                if (best > alpha) {
                    alpha = best;
                    if (alpha >= beta || best >= SCORE_MAX) {
                        beta_cut = true;
                        break;
                    }
                }
            } else if (sc > second_best) {
                second_best = sc;
            }
        }

        if (out_pv_node_share != nullptr) {
            const uint64_t total_iter_nodes = ts.nodes - nodes_before;
            *out_pv_node_share = (total_iter_nodes > 0ULL)
                ? (static_cast<double>(move0_nodes) / static_cast<double>(total_iter_nodes))
                : 1.0;
        }
        if (out_easy_move != nullptr) {
            *out_easy_move = (!beta_cut && best > a0 && best < b0 &&
                              (n == 1 || (second_best <= best - 384)));
        }

        if (best_sq != MOVE_NONE && (best > a0 || out_best_move == MOVE_NONE)) {
            out_best_move = static_cast<int>(best_sq);
        }
        if (ts.corr_hist != nullptr && depth >= 4 && std::abs(best) < SCORE_MAX - 128) {
            const int corr_static = apply_corr(
                eval_static_score_only(eval, P, O, ply, moves),
                P, O, ply, empties, MOVE_NONE, cfg, ts
            );
            const bool bound_ok = (best > a0 && best < b0) ||
                                  (best >= b0 && best > corr_static) ||
                                  (best <= a0 && best < corr_static);
            if (bound_ok) {
                ts.corr_hist->update(P, O, ply, empties, MOVE_NONE, depth, best - corr_static);
            }
        }
        const int16_t clamped  = static_cast<int16_t>(std::clamp(best, -SCORE_MAX, SCORE_MAX));
        const int16_t store_lo = (best > a0) ? clamped : static_cast<int16_t>(-SCORE_INF);
        const int16_t store_hi = (best < b0) ? clamped : static_cast<int16_t>( SCORE_INF);
        const uint8_t root_cost = encode_tt_cost(ts.nodes - nodes_before);
        tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                      store_lo, store_hi, best_sq, gen_, st, root_cost);
        if (depth >= 2) {
            pv_tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                             store_lo, store_hi, best_sq, gen_, st, root_cost);
        }
        return best;
    }

    int eval_static_score_only(const Eval& eval, uint64_t P, uint64_t O,
                               int ply, uint64_t moves) const noexcept {
        if constexpr (detail::has_eval_score_only_v<Eval>) {
            (void)P; (void)O; (void)moves;
            return static_cast<int>(eval.evaluate_score_only(ply));
        } else {
            return static_cast<int>(eval.evaluate_with_moves(P, O, ply, moves).score);
        }
    }

    int apply_corr(int raw_sc, uint64_t P, uint64_t O, int ply, int empties,
                   uint8_t prev_sq, const SearchConfig& /*cfg*/,
                   const detail::ThreadState& ts) const noexcept {
        if (ts.corr_hist == nullptr) {
            return std::clamp(raw_sc, -SCORE_MAX, SCORE_MAX);
        }
        const int corr = ts.corr_hist->probe_q8(P, O, ply, empties, prev_sq, ts.corr_scale_q8);
        return std::clamp(raw_sc + corr, -SCORE_MAX, SCORE_MAX);
    }

    // E13-B: Zero make/unmake 1-ply shallow lookahead MO (NO_SELECTIVITY, no TT writes, fair node count)
    int eval_1ply_mo_nott(uint64_t cP, uint64_t cO, uint64_t c_moves, int child_ply,
                          int child_beta_cut,
                          const detail::pre_inv_state_t<Eval>& child_d1_st,
                          const Eval& eval, detail::ThreadState& ts) const noexcept {
        ++ts.nodes;
        if (c_moves == 0ULL) {
            if (bb::get_moves(cO, cP) == 0ULL) {
                return final_disc_diff(cP, cO) * SCORE_UNIT;
            }
            return -static_cast<int>(eval.evaluate_stateless_fast(cO, cP, child_ply).score);
        }
        constexpr uint64_t kCorners = 0x8100000000000081ULL;
        const uint64_t empty_c = (~(cP | cO)) & kCorners;
        const uint64_t bad_x = ((empty_c & 0x0000000000000001ULL) << 9)
                             | ((empty_c & 0x0000000000000080ULL) << 7)
                             | ((empty_c & 0x0100000000000000ULL) >> 7)
                             | ((empty_c & 0x8000000000000000ULL) >> 9);
        const uint64_t tiers[3] = {
            c_moves & kCorners,
            c_moves & ~(kCorners | bad_x),
            c_moves & bad_x
        };
        int best = -SCORE_INF;
        const bb::FlipContextHybrid fctx(cP, cO);
        for (int t = 0; t < 3; ++t) {
            uint64_t rem = tiers[t];
            while (rem) {
                const int r = bb::ctz(rem);
                rem &= (rem - 1);
                const uint64_t fl2 = fctx.calc_flip_unchecked(r);
                if ((cO ^ fl2) == 0ULL) {
                    return SCORE_MAX;
                }
                ++ts.nodes;
                int gc_sc = 0;
                if constexpr (detail::has_mo_delta_v<Eval>) {
                    gc_sc = -static_cast<int>(eval.eval_mo_delta_neon(child_d1_st, r, fl2, child_ply + 1));
                }
                if (gc_sc > best) {
                    best = gc_sc;
                    if (best >= child_beta_cut) {
                        return best;
                    }
                }
            }
        }
        return best;
    }

    // E18-B: 2-Q NEON 1-ply shallow lookahead MO using 6-stage MidMoEval (NO_SELECTIVITY, no TT writes)
    [[gnu::noinline]]
    int eval_1ply_mo_mid3(uint64_t cP, uint64_t cO, uint64_t c_moves, int child_ply,
                          int child_beta_cut,
                          const eval::EndgameMoEval::MoState3& child_st,
                          const eval::MidMoEval& mid_mo, detail::ThreadState& ts) const noexcept {
        ++ts.nodes;
        if (c_moves == 0ULL) {
            if (bb::get_moves(cO, cP) == 0ULL) {
                return final_disc_diff(cP, cO) * SCORE_UNIT;
            }
            const auto pass_st = eval::EndgameMoEval::invert_v3(child_st);
            return -static_cast<int>(mid_mo.evaluate_state(pass_st, child_ply));
        }
        const auto inv_c = eval::EndgameMoEval::invert_v3(child_st);
        constexpr uint64_t kCorners = 0x8100000000000081ULL;
        const uint64_t empty_c = (~(cP | cO)) & kCorners;
        const uint64_t bad_x = ((empty_c & 0x0000000000000001ULL) << 9)
                             | ((empty_c & 0x0000000000000080ULL) << 7)
                             | ((empty_c & 0x0100000000000000ULL) >> 7)
                             | ((empty_c & 0x8000000000000000ULL) >> 9);
        const uint64_t tiers[3] = {
            c_moves & kCorners,
            c_moves & ~(kCorners | bad_x),
            c_moves & bad_x
        };
        int best = -SCORE_INF;
        const bb::FlipContextHybrid fctx(cP, cO);
        const int8_t* mid_w = mid_mo.stage_weights(child_ply + 1);
        const int32_t mid_b = mid_mo.stage_bias(child_ply + 1);
        for (int t = 0; t < 3; ++t) {
            uint64_t rem = tiers[t];
            while (rem) {
                const int r = bb::ctz(rem);
                rem &= (rem - 1);
                const uint64_t fl2 = fctx.calc_flip_unchecked(r);
                if ((cO ^ fl2) == 0ULL) {
                    return SCORE_MAX;
                }
                ++ts.nodes;
                const auto gc_st = eval::EndgameMoEval::step_from_inv_v3(inv_c, r, fl2);
                const int gc_sc = -static_cast<int>(mid_mo.evaluate_state_with_ptr(gc_st, mid_w, mid_b));
                if (gc_sc > best) {
                    best = gc_sc;
                    if (best >= child_beta_cut) {
                        return best;
                    }
                }
            }
        }
        return best;
    }

    [[gnu::noinline]]
    int eval_d1_leaf_pass(uint64_t P, uint64_t O, int sq, uint64_t fl,
                          uint64_t cP, uint64_t cO, int ply, int empties,
                          bool stateless_only, const SearchConfig& cfg,
                          Eval& eval, const detail::ThreadState& ts) noexcept {
        const uint64_t back_moves = bb::get_moves(cO, cP);
        if (back_moves == 0ULL) {
            return final_disc_diff(cP, cO) * SCORE_UNIT;
        }
        eval::EvalOutput eo;
        if (stateless_only) {
            eo = eval.evaluate_stateless(cO, cP, ply + 1);
        } else {
            if constexpr (Eval::kIncremental) {
                eval.make_move(P, O, sq, fl);
                eval.make_pass();
            }
            eo = eval.evaluate_with_moves(cO, cP, ply + 1, back_moves);
            if constexpr (Eval::kIncremental) {
                eval.unmake_pass();
                eval.unmake_move(P, O, sq, fl);
            }
        }
        return -apply_corr(eo.score, cO, cP, ply + 1, empties - 1, MOVE_NONE, cfg, ts);
    }

    template <typename E = Eval>
    [[gnu::noinline]]
    int eval_d1_fg_record(const detail::pre_inv_state_t<E>& d1_st, int sq, uint64_t fl,
                          uint64_t cP, uint64_t cO, int ply, int alpha, int fg_mode,
                          bool use_fg, uint64_t c_moves, int empties,
                          const SearchConfig& cfg, E& eval, detail::ThreadState& ts) noexcept {
        if constexpr (detail::has_cascade_fg_v<E>) {
            int16_t ys1 = 0, yg2 = 0, yfull = 0;
            uint16_t sig = 0;
            eval.evaluate_d1_child_components(d1_st, sq, fl, cP, cO, ply + 1, c_moves,
                                              ys1, yg2, yfull, sig);
            ts.fg_collector->template record_leaf<E>(
                static_cast<uint8_t>(E::stage_for_ply(ply + 1)),
                static_cast<uint8_t>(fg_mode),
                static_cast<uint8_t>(empties - 1),
                -alpha - 1, ys1, yg2, yfull, sig
            );
            const int raw_sc = use_fg
                ? static_cast<int>(eval.evaluate_d1_child(d1_st, sq, fl, cP, cO, ply + 1,
                                                          -alpha - 1, -alpha, fg_mode, true, c_moves,
                                                          nullptr, nullptr, empties - 1).score)
                : static_cast<int>(yfull);
            return apply_corr(raw_sc, cP, cO, ply + 1, empties - 1, static_cast<uint8_t>(sq), cfg, ts);
        } else {
            (void)d1_st; (void)sq; (void)fl; (void)cP; (void)cO; (void)ply; (void)alpha;
            (void)fg_mode; (void)use_fg; (void)c_moves; (void)empties; (void)cfg; (void)eval; (void)ts;
            return 0;
        }
    }

    __attribute__((always_inline))
    inline void sync_fg_margins(const SearchConfig& cfg, detail::ThreadState& ts) const noexcept {
        if (__builtin_expect(ts.fg_mpc_cached != static_cast<const void*>(mpc_) || ts.fg_mult_cached != cfg.fast_gate_mult, 0)) {
            ts.fg_mpc_cached = static_cast<const void*>(mpc_);
            ts.fg_mult_cached = cfg.fast_gate_mult;
            for (int st = 0; st < 6; ++st) {
                const float sig = (mpc_ != nullptr) ? mpc_->fast_gate_sigma(st) : 640.0f;
                ts.fg_margins[static_cast<size_t>(st)] = static_cast<int>(std::ceil(cfg.fast_gate_mult * sig));
            }
        }
    }

    template <typename E = Eval>
    [[gnu::noinline]]
    int pvs_depth1_nws_core(uint64_t P, uint64_t O, int alpha, int ply, int empties,
                            uint8_t mpc_lvl, const SearchConfig& cfg, E& eval,
                            detail::ThreadState& ts, uint8_t prev_sq, uint64_t moves,
                            uint8_t mpc_probe_depth,
                            const detail::pre_inv_state_t<E>& d1_st,
                            bool has_pre_d1) noexcept {
        [[maybe_unused]] const bool st = (cfg.num_threads <= 1);
        [[maybe_unused]] const int beta = alpha + 1;
        [[maybe_unused]] uint64_t key = 0ULL;
        TTData td{};
        uint8_t tt_m1 = MOVE_NONE;
        uint8_t tt_m2 = MOVE_NONE;
        if constexpr (detail::needs_leaf_moves_v<E>) {
            key = hash_board(P, O);
            if (tt_probe_fast(key, td, st)) {
                tt_m1 = td.best_move;
                tt_m2 = td.second_move;
                if (td.is_exact && td.mpc_level == 0 && td.depth >= empties) {
                    const int lo = (td.score_lo <= -SCORE_INF) ? -SCORE_INF : static_cast<int>(td.score_lo) * SCORE_UNIT;
                    const int hi = (td.score_hi >=  SCORE_INF) ?  SCORE_INF : static_cast<int>(td.score_hi) * SCORE_UNIT;
                    if (lo >= beta)  return lo;
                    if (hi <= alpha) return hi;
                    if (lo == hi)    return lo;
                } else if (!td.is_exact && td.depth >= 1 && td.mpc_level <= mpc_lvl) {
                    if (td.score_lo >= beta)  return td.score_lo;
                    if (td.score_hi <= alpha) return td.score_hi;
                    if (td.mpc_level == mpc_lvl && td.score_lo == td.score_hi) return td.score_lo;
                }
            }
        }

        const bool use_fg = detail::has_cascade_fg_v<E>
            ? (cfg.fast_gate && (mpc_lvl > 0) && std::abs(alpha) < SCORE_MAX)
            : (E::kHasFastGate && cfg.fast_gate && std::abs(alpha) < SCORE_MAX);
        [[maybe_unused]] const int fg_mode = (mpc_probe_depth > 0) ? 1 : 0;
        const int fg_margin = (!detail::has_cascade_fg_v<E> && use_fg)
            ? ts.fg_margins[static_cast<size_t>(std::min((ply + 1) / 10, 5))]
            : 0;

        int best = -SCORE_INF;
        uint8_t best_sq = MOVE_NONE;
#if defined(__ARM_NEON) || defined(__aarch64__)
        if constexpr (!detail::needs_leaf_moves_v<E> && detail::has_reg_diff_v<E> &&
                      !detail::has_cascade_fg_v<E> && detail::has_d1_batch_v3_pure_v<E>) {
            if (moves != 0ULL && empties - 1 >= cfg.d1_skip_moves_empties &&
                ts.corr_hist == nullptr && eval.has_v3_pure_ds32()) {
                uint64_t tiers[4];
                int n_tiers = 0;
                if ((moves & (moves - 1ULL)) == 0ULL) {
                    tiers[0] = moves;
                    n_tiers = 1;
                } else {
                    constexpr uint64_t kCorners = 0x8100000000000081ULL;
                    const uint64_t empty_c = (~(P | O)) & kCorners;
                    const uint64_t bad_x = ((empty_c & 0x0000000000000001ULL) << 9)
                                         | ((empty_c & 0x0000000000000080ULL) << 7)
                                         | ((empty_c & 0x0100000000000000ULL) >> 7)
                                         | ((empty_c & 0x8000000000000000ULL) >> 9);
                    const uint64_t m_corners = moves & kCorners;
                    uint64_t kc_bits = 0ULL;
                    const uint8_t k0 = ts.killers[ply & 63][0];
                    const uint8_t cm = (prev_sq < 64) ? ts.countermoves[ply & 1][prev_sq] : MOVE_NONE;
                    if (k0 < 64) kc_bits |= (1ULL << k0);
                    if (cm < 64) kc_bits |= (1ULL << cm);
                    const uint64_t m_kc   = (moves & ~kCorners) & kc_bits;
                    const uint64_t m_norm = moves & ~(kCorners | m_kc | bad_x);
                    const uint64_t m_badx = (moves & bad_x) & ~m_kc;
                    if (m_corners) tiers[n_tiers++] = m_corners;
                    if (m_kc)      tiers[n_tiers++] = m_kc;
                    if (m_norm)    tiers[n_tiers++] = m_norm;
                    if (m_badx)    tiers[n_tiers++] = m_badx;
                }
                const int rc = use_fg
                    ? eval.template eval_d1_nws_batch_v3_pure<true>(
                          P, O, d1_st, ply + 1, alpha, fg_margin, tiers, n_tiers, ts.nodes, best, best_sq)
                    : eval.template eval_d1_nws_batch_v3_pure<false>(
                          P, O, d1_st, ply + 1, alpha, fg_margin, tiers, n_tiers, ts.nodes, best, best_sq);
                if (rc == 1) {
                    ts.update_killer(ply, best_sq);
                    ts.update_countermove(ply, prev_sq, best_sq);
                }
                return best;
            }
        }
#endif
        const bb::FlipContextHybrid fctx(P, O);

        auto eval_one_move = [&](int sq) -> bool {
            const uint64_t fl = fctx.calc_flip_unchecked(sq);
            const uint64_t cP = O ^ fl;
            if (cP == 0ULL) {
                best = SCORE_MAX;
                best_sq = static_cast<uint8_t>(sq);
                return true;
            }
            const uint64_t cO = P ^ fl ^ (1ULL << sq);

            ++ts.nodes;
            const uint8_t sq8 = static_cast<uint8_t>(sq);
            int child_sc;
            if constexpr (!detail::needs_leaf_moves_v<E> && detail::has_reg_diff_v<E> && !detail::has_cascade_fg_v<E>) {
                if (empties - 1 >= cfg.d1_skip_moves_empties) {
                    const eval::EvalOutput eo = eval.evaluate_d1_child(
                        d1_st, sq, fl, cP, cO, ply + 1,
                        -alpha - 1, -alpha, fg_margin, use_fg, ~0ULL
                    );
                    child_sc = apply_corr(eo.score, cP, cO, ply + 1, empties - 1, sq8, cfg, ts);
                } else {
                    const uint64_t c_moves = bb::get_moves(cP, cO);
                    if (__builtin_expect(c_moves == 0ULL, 0)) {
                        child_sc = eval_d1_leaf_pass(P, O, sq, fl, cP, cO, ply, empties,
                                                     has_pre_d1, cfg, eval, ts);
                    } else {
                        const eval::EvalOutput eo = eval.evaluate_d1_child(
                            d1_st, sq, fl, cP, cO, ply + 1,
                            -alpha - 1, -alpha, fg_margin, use_fg, c_moves
                        );
                        child_sc = apply_corr(eo.score, cP, cO, ply + 1, empties - 1, sq8, cfg, ts);
                    }
                }
            } else {
                const uint64_t c_moves = bb::get_moves(cP, cO);
                if (__builtin_expect(c_moves == 0ULL, 0)) {
                    child_sc = eval_d1_leaf_pass(P, O, sq, fl, cP, cO, ply, empties,
                                                 has_pre_d1, cfg, eval, ts);
                } else {
                    if constexpr (detail::has_cascade_fg_v<E>) {
                        if (__builtin_expect(ts.fg_collector != nullptr, 0) &&
                            empties - 1 > 20 && std::abs(-alpha - 1) < SCORE_MAX) {
                            child_sc = eval_d1_fg_record(d1_st, sq, fl, cP, cO, ply, alpha,
                                                         fg_mode, use_fg, c_moves, empties, cfg, eval, ts);
                        } else {
                            const eval::EvalOutput eo = eval.evaluate_d1_child(
                                d1_st, sq, fl, cP, cO, ply + 1,
                                -alpha - 1, -alpha, fg_mode, use_fg, c_moves,
                                nullptr, nullptr, empties - 1
                            );
                            child_sc = apply_corr(eo.score, cP, cO, ply + 1, empties - 1, sq8, cfg, ts);
                        }
                    } else if constexpr (detail::has_reg_diff_v<E>) {
                        const eval::EvalOutput eo = eval.evaluate_d1_child(
                            d1_st, sq, fl, cP, cO, ply + 1,
                            -alpha - 1, -alpha, fg_margin, use_fg, c_moves
                        );
                        child_sc = apply_corr(eo.score, cP, cO, ply + 1, empties - 1, sq8, cfg, ts);
                    } else {
                        if constexpr (E::kIncremental) eval.make_move(P, O, sq, fl);
                        eval::EvalOutput eo;
                        if (use_fg) {
                            bool dummy_hit = false;
                            eo = eval.evaluate_lazy(cP, cO, ply + 1, -alpha - 1, -alpha, fg_margin, dummy_hit);
                        } else {
                            eo = eval.evaluate_with_moves(cP, cO, ply + 1, c_moves);
                        }
                        if constexpr (E::kIncremental) eval.unmake_move(P, O, sq, fl);
                        child_sc = apply_corr(eo.score, cP, cO, ply + 1, empties - 1, sq8, cfg, ts);
                    }
                }
            }

            const int sc = -child_sc;
            if (sc > best) {
                best = sc;
                best_sq = sq8;
                if (best > alpha) {
                    ts.update_killer(ply, best_sq);
                    ts.update_countermove(ply, prev_sq, best_sq);
                    return true;
                }
            }
            return false;
        };

        uint64_t rem = moves;
        bool cut = false;
        if constexpr (detail::needs_leaf_moves_v<E>) {
            if (tt_m1 < 64 && ((rem >> tt_m1) & 1ULL)) {
                rem &= ~(1ULL << tt_m1);
                cut = eval_one_move(static_cast<int>(tt_m1));
            }
            if (!cut && tt_m2 < 64 && ((rem >> tt_m2) & 1ULL)) {
                rem &= ~(1ULL << tt_m2);
                cut = eval_one_move(static_cast<int>(tt_m2));
            }
        }

        if (!cut && rem != 0ULL) {
            uint64_t cur_m = rem;
            int tier = 4;
            uint64_t m_kc = 0ULL, m_norm = 0ULL, m_badx = 0ULL;
            if ((rem & (rem - 1ULL)) != 0ULL) {
                constexpr uint64_t kCorners = 0x8100000000000081ULL;
                const uint64_t empty_c = (~(P | O)) & kCorners;
                const uint64_t bad_x = ((empty_c & 0x0000000000000001ULL) << 9)
                                     | ((empty_c & 0x0000000000000080ULL) << 7)
                                     | ((empty_c & 0x0100000000000000ULL) >> 7)
                                     | ((empty_c & 0x8000000000000000ULL) >> 9);

                const uint64_t m_corners = rem & kCorners;
                uint64_t kc_bits = 0ULL;
                const uint8_t k0 = ts.killers[ply & 63][0];
                const uint8_t cm = (prev_sq < 64) ? ts.countermoves[ply & 1][prev_sq] : MOVE_NONE;
                if (k0 < 64) kc_bits |= (1ULL << k0);
                if (cm < 64) kc_bits |= (1ULL << cm);
                m_kc   = (rem & ~kCorners) & kc_bits;
                m_norm = rem & ~(kCorners | m_kc | bad_x);
                m_badx = (rem & bad_x) & ~m_kc;
                cur_m  = m_corners;
                tier   = 0;
            }
            for (;;) {
                if (cur_m == 0ULL) {
                    if (++tier >= 4) break;
                    cur_m = (tier == 1) ? m_kc : ((tier == 2) ? m_norm : m_badx);
                    continue;
                }
                const int sq = bb::ctz(cur_m);
                cur_m &= (cur_m - 1);
                if (eval_one_move(sq)) {
                    cut = true;
                    break;
                }
            }
        }

        if constexpr (detail::needs_leaf_moves_v<E>) {
            const int16_t clamped  = static_cast<int16_t>(std::clamp(best, -SCORE_MAX, SCORE_MAX));
            const int16_t store_lo = (best > alpha) ? clamped : static_cast<int16_t>(-SCORE_INF);
            const int16_t store_hi = (best < beta)  ? clamped : static_cast<int16_t>( SCORE_INF);
            tt_store_fast(key, 1, false, mpc_lvl, store_lo, store_hi, best_sq, gen_, st);
        }
        return best;
    }

    template <typename E = Eval>
    [[gnu::noinline]]
    int pvs_depth1_nws_prep(uint64_t P, uint64_t O, int alpha, int ply, int empties,
                            uint8_t mpc_lvl, const SearchConfig& cfg, E& eval,
                            detail::ThreadState& ts,
                            uint8_t prev_sq, uint64_t pre_moves, uint8_t mpc_probe_depth) noexcept {
        const uint64_t moves = (pre_moves != ~0ULL) ? pre_moves : bb::get_moves(P, O);
        if (moves == 0ULL) {
            const uint64_t opp_moves = bb::get_moves(O, P);
            if (opp_moves == 0ULL) {
                return final_disc_diff(P, O) * SCORE_UNIT;
            }
            if constexpr (E::kIncremental) eval.make_pass();
            const int sc = pvs_depth1_nws_prep(O, P, -alpha - 1, ply, empties, mpc_lvl, cfg, eval, ts,
                                               MOVE_NONE, opp_moves, mpc_probe_depth);
            if constexpr (E::kIncremental) eval.unmake_pass();
            if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
            return -sc;
        }
        sync_fg_margins(cfg, ts);
        detail::pre_inv_state_t<E> d1_st_local{};
        if constexpr (detail::has_reg_diff_v<E>) {
            eval.prepare_d1_state(d1_st_local);
        }
        return pvs_depth1_nws_core(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                   prev_sq, moves, mpc_probe_depth, d1_st_local, false);
    }

    // E5-A: Dedicated zero-sort, pre-inverted 0-unmake depth==1 NWS hot path
    __attribute__((always_inline))
    inline int pvs_depth1_nws(uint64_t P, uint64_t O, int alpha, int ply, int empties,
                              uint8_t mpc_lvl, const SearchConfig& cfg, Eval& eval,
                              detail::ThreadState& ts,
                              uint8_t prev_sq = MOVE_NONE, uint64_t pre_moves = ~0ULL,
                              uint8_t mpc_probe_depth = 0,
                              const detail::pre_inv_state_t<Eval>* pre_d1_st = nullptr) noexcept {
        ++ts.nodes;
        if (check_abort_fast(ts.abort, ts.nodes)) return SCORE_ABORT;
        if constexpr (detail::has_reg_diff_v<Eval>) {
            if (__builtin_expect(pre_d1_st != nullptr && pre_moves != ~0ULL && pre_moves != 0ULL, 1)) {
                return pvs_depth1_nws_core(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                           prev_sq, pre_moves, mpc_probe_depth, *pre_d1_st, true);
            }
        }
        return pvs_depth1_nws_prep(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                   prev_sq, pre_moves, mpc_probe_depth);
    }

    [[gnu::noinline]]
    bool d2_static_mpc_cut(uint64_t P, uint64_t O, uint64_t moves, int alpha, int beta,
                           int ply, int empties, uint8_t prev_sq,
                           const SearchConfig& cfg, const Eval& eval,
                           const detail::ThreadState& ts,
                           const detail::pre_inv_state_t<Eval>& d2_st,
                           int& out_ret) const noexcept {
        MpcEntry me{};
        if (!mpc_->get_entry(ply, 2, me)) return false;
        const float t_d2 = std::max(cfg.mpc_t_base + cfg.static_mpc_d2_t_offset, 1.30f);
        int static_sc;
        int s_margin;
        if constexpr (!detail::needs_leaf_moves_v<Eval> && detail::has_d2_to_d1_v<Eval> &&
                      detail::has_eval_score_from_d2_state_v<Eval>) {
            s_margin = mpc_->calc_margin(me, t_d2, ply, empties, 0u, cfg.mpc_dyn_t, cfg.mpc_dyn_t_slope);
            if constexpr (Eval::kHasFastGate && detail::has_eval_score_from_d2_state_lazy_v<Eval>) {
                if (cfg.fast_gate && ts.corr_hist == nullptr &&
                    std::abs(me.a - 1.0f) < 1e-4f && std::abs(me.b) < 1e-4f) {
                    const float fg_sig = mpc_->fast_gate_sigma(ply / 10);
                    const int fg_margin = static_cast<int>(std::ceil(cfg.fast_gate_mult * fg_sig));
                    static_sc = static_cast<int>(eval.eval_score_from_d2_state_lazy(
                        ply, d2_st, alpha - s_margin, beta + s_margin, fg_margin));
                } else {
                    static_sc = static_cast<int>(eval.eval_score_from_d2_state(ply, d2_st));
                }
            } else {
                static_sc = static_cast<int>(eval.eval_score_from_d2_state(ply, d2_st));
            }
            static_sc = apply_corr(static_sc, P, O, ply, empties, prev_sq, cfg, ts);
        } else {
            (void)d2_st;
            const eval::EvalOutput seo = eval.evaluate_with_moves(P, O, ply, moves);
            static_sc = apply_corr(static_cast<int>(seo.score), P, O, ply, empties, prev_sq, cfg, ts);
            const uint16_t leaf_sig = Eval::kHasSigma ? seo.sigma : 0u;
            s_margin = mpc_->calc_margin(me, t_d2, ply, empties, leaf_sig, cfg.mpc_dyn_t, cfg.mpc_dyn_t_slope);
        }
        const int pred = MpcTable::predict_score(me, static_sc);
        if (beta + s_margin <= SCORE_MAX && pred >= beta + s_margin) {
            out_ret = beta;
            return true;
        }
        if (alpha - s_margin >= -SCORE_MAX && pred <= alpha - s_margin) {
            out_ret = alpha;
            return true;
        }
        return false;
    }

    template <bool SingleThread>
    [[gnu::noinline]]
    bool d2_search_rest(uint64_t P, uint64_t O, uint64_t rem, int alpha, int ply, int empties,
                        uint8_t mpc_lvl, uint8_t prev_sq, uint8_t mpc_probe_depth,
                        const bb::FlipContextHybrid& fctx,
                        const detail::pre_inv_state_t<Eval>& d2_st,
                        const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                        int& best, uint8_t& best_sq, bool& aborted) noexcept {
        constexpr uint64_t kCorners = 0x8100000000000081ULL;
        const uint64_t empty_c = (~(P | O)) & kCorners;
        const uint64_t bad_x = ((empty_c & 0x0000000000000001ULL) << 9)
                             | ((empty_c & 0x0000000000000080ULL) << 7)
                             | ((empty_c & 0x0100000000000000ULL) >> 7)
                             | ((empty_c & 0x8000000000000000ULL) >> 9);
        struct D2Move {
            uint64_t fl;
            uint64_t c_moves;
            int      ord;
            uint8_t  sq;
        };
        D2Move d2_list[MAX_MOVES];
        int d2_n = 0;
        const uint8_t k1 = ts.killers[ply & 63][1];
        uint64_t m = rem;
        while (m) {
            const int sq = bb::ctz(m);
            m &= (m - 1ULL);
            const uint64_t fl = fctx.calc_flip_unchecked(sq);
            const uint64_t cP = O ^ fl;
            if (cP == 0ULL) {
                best = SCORE_MAX;
                best_sq = static_cast<uint8_t>(sq);
                return true;
            }
            const uint64_t cO = P ^ fl ^ (1ULL << sq);
            if constexpr (detail::needs_leaf_moves_v<Eval>) {
                tt_.prefetch(hash_board(cP, cO));
            }
            const uint64_t c_moves = bb::get_moves(cP, cO);
            const int opp_wmob = bb::popcount(c_moves) + bb::popcount_corners(c_moves);
            int ord = ts.history[ply & 1][sq] + detail::STATIC_SQ_BONUS[sq] - opp_wmob * 16;
            if (sq == k1) ord += 32;
            if (((bad_x >> sq) & 1ULL) != 0ULL) ord -= 48;
            d2_list[d2_n++] = D2Move{fl, c_moves, ord, static_cast<uint8_t>(sq)};
        }
        uint8_t d2_ord[MAX_MOVES];
        for (int i = 0; i < d2_n; ++i) d2_ord[i] = static_cast<uint8_t>(i);
        for (int i = 0; i < d2_n; ++i) {
            int bi = i;
            for (int j = i + 1; j < d2_n; ++j) {
                if (d2_list[d2_ord[j]].ord > d2_list[d2_ord[bi]].ord) bi = j;
            }
            if (bi != i) std::swap(d2_ord[i], d2_ord[bi]);
            const auto& dm = d2_list[d2_ord[i]];
            const uint64_t cP = O ^ dm.fl;
            const uint64_t cO = P ^ dm.fl ^ (1ULL << dm.sq);
            int child_sc;
            if constexpr (!detail::needs_leaf_moves_v<Eval> && detail::has_d2_to_d1_v<Eval>) {
                if (__builtin_expect(dm.c_moves != 0ULL, 1)) {
                    detail::pre_inv_state_t<Eval> child_d1_st;
                    eval.compute_d2_to_d1_state(d2_st, dm.sq, dm.fl, child_d1_st);
                    child_sc = pvs_depth1_nws(
                        cP, cO, -alpha - 1, ply + 1, empties - 1, mpc_lvl, cfg, eval, ts,
                        dm.sq, dm.c_moves, mpc_probe_depth, &child_d1_st
                    );
                } else {
                    if constexpr (Eval::kIncremental) eval.make_move(P, O, dm.sq, dm.fl);
                    child_sc = pvs_depth1_nws(
                        cP, cO, -alpha - 1, ply + 1, empties - 1, mpc_lvl, cfg, eval, ts,
                        dm.sq, dm.c_moves, mpc_probe_depth
                    );
                    if constexpr (Eval::kIncremental) eval.unmake_move(P, O, dm.sq, dm.fl);
                }
            } else {
                if constexpr (Eval::kIncremental) eval.make_move(P, O, dm.sq, dm.fl);
                child_sc = pvs_depth1_nws(
                    cP, cO, -alpha - 1, ply + 1, empties - 1, mpc_lvl, cfg, eval, ts,
                    dm.sq, dm.c_moves, mpc_probe_depth
                );
                if constexpr (Eval::kIncremental) eval.unmake_move(P, O, dm.sq, dm.fl);
            }
            if (std::abs(child_sc) >= SCORE_ABORT) {
                aborted = true;
                return true;
            }
            const int sc = -child_sc;
            if (sc > best) {
                best = sc;
                best_sq = dm.sq;
                if (best > alpha) {
                    ts.update_killer(ply, best_sq);
                    ts.update_countermove(ply, prev_sq, best_sq);
                    return true;
                }
            }
        }
        return false;
    }

    // Step 5: Dedicated zero-sort, TT-probe/store depth==2 NWS hot path.
    // Eliminates OrderedMove[36], move_order/sort, MPC/LMR checks, and uses zero-make d2->d1 chaining.
    template <bool SingleThread>
    [[gnu::noinline]]
    int pvs_depth2_nws_impl(uint64_t P, uint64_t O, int alpha, int ply, int empties,
                            uint8_t mpc_lvl, const SearchConfig& cfg, Eval& eval,
                            detail::ThreadState& ts,
                            uint8_t prev_sq = MOVE_NONE, uint64_t pre_moves = ~0ULL,
                            uint8_t mpc_probe_depth = 0, uint64_t pre_key = 0ULL,
                            bool tt_already_probed = false,
                            uint8_t pre_tt_m1 = MOVE_NONE,
                            uint8_t pre_tt_m2 = MOVE_NONE) noexcept {
        ++ts.nodes;
        if (check_abort_fast(ts.abort, ts.nodes)) return SCORE_ABORT;

        const int beta = alpha + 1;
        uint8_t tt_m1 = pre_tt_m1;
        uint8_t tt_m2 = pre_tt_m2;
        if (!tt_already_probed && pre_moves != 0ULL && cfg.d2_tt_probe) {
            const uint64_t key = (pre_key != 0ULL) ? pre_key : hash_board(P, O);
            TTData td{};
            if (tt_probe_fast(key, td, SingleThread)) {
                tt_m1 = td.best_move;
                tt_m2 = td.second_move;
                if (td.is_exact && td.mpc_level == 0 && td.depth >= empties) {
                    const int lo = (td.score_lo <= -SCORE_INF) ? -SCORE_INF : static_cast<int>(td.score_lo) * SCORE_UNIT;
                    const int hi = (td.score_hi >=  SCORE_INF) ?  SCORE_INF : static_cast<int>(td.score_hi) * SCORE_UNIT;
                    if (lo >= beta)  return lo;
                    if (hi <= alpha) return hi;
                    if (lo == hi)    return lo;
                } else if (!td.is_exact && td.depth >= 2 && td.mpc_level <= mpc_lvl) {
                    if (td.score_lo >= beta)  return td.score_lo;
                    if (td.score_hi <= alpha) return td.score_hi;
                    if (td.mpc_level == mpc_lvl && td.score_lo == td.score_hi) return td.score_lo;
                }
            }
        }

        const uint64_t moves = (pre_moves != ~0ULL) ? pre_moves : bb::get_moves(P, O);
        if (__builtin_expect(moves == 0ULL, 0)) {
            const uint64_t opp_moves = bb::get_moves(O, P);
            if (opp_moves == 0ULL) {
                return final_disc_diff(P, O) * SCORE_UNIT;
            }
            if constexpr (Eval::kIncremental) eval.make_pass();
            const int sc = pvs_depth2_nws_impl<SingleThread>(
                O, P, -alpha - 1, ply, empties, mpc_lvl, cfg, eval, ts,
                MOVE_NONE, opp_moves, mpc_probe_depth);
            if constexpr (Eval::kIncremental) eval.unmake_pass();
            if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
            return -sc;
        }

        [[maybe_unused]] detail::pre_inv_state_t<Eval> d2_st;
        if constexpr (!detail::needs_leaf_moves_v<Eval> && detail::has_d2_to_d1_v<Eval>) {
            eval.prepare_d2_state(d2_st);
        }

        sync_fg_margins(cfg, ts);
        if (__builtin_expect(cfg.static_mpc, 0) && cfg.mpc_enabled && mpc_ != nullptr && mpc_lvl > 0 &&
            mpc_probe_depth == 0 && empties > 2 &&
            std::abs(alpha) < SCORE_MAX && std::abs(beta) < SCORE_MAX) {
            int sm_ret = 0;
            if (d2_static_mpc_cut(P, O, moves, alpha, beta, ply, empties, prev_sq, cfg, eval, ts, d2_st, sm_ret)) {
                return sm_ret;
            }
        }

        int best = -SCORE_INF;
        uint8_t best_sq = MOVE_NONE;
        bool aborted = false;
        const bb::FlipContextHybrid fctx(P, O);

        auto search_child_d1 = [&](int sq, uint64_t fl, uint64_t cP, uint64_t cO, uint64_t c_moves) -> bool {
            int child_sc;
            if constexpr (!detail::needs_leaf_moves_v<Eval> && detail::has_d2_to_d1_v<Eval>) {
                if (__builtin_expect(c_moves != 0ULL, 1)) {
                    detail::pre_inv_state_t<Eval> child_d1_st;
                    eval.compute_d2_to_d1_state(d2_st, sq, fl, child_d1_st);
                    child_sc = pvs_depth1_nws(
                        cP, cO, -alpha - 1, ply + 1, empties - 1, mpc_lvl, cfg, eval, ts,
                        static_cast<uint8_t>(sq), c_moves, mpc_probe_depth, &child_d1_st
                    );
                } else {
                    if constexpr (Eval::kIncremental) eval.make_move(P, O, sq, fl);
                    child_sc = pvs_depth1_nws(
                        cP, cO, -alpha - 1, ply + 1, empties - 1, mpc_lvl, cfg, eval, ts,
                        static_cast<uint8_t>(sq), c_moves, mpc_probe_depth
                    );
                    if constexpr (Eval::kIncremental) eval.unmake_move(P, O, sq, fl);
                }
            } else {
                if constexpr (Eval::kIncremental) eval.make_move(P, O, sq, fl);
                child_sc = pvs_depth1_nws(
                    cP, cO, -alpha - 1, ply + 1, empties - 1, mpc_lvl, cfg, eval, ts,
                    static_cast<uint8_t>(sq), c_moves, mpc_probe_depth
                );
                if constexpr (Eval::kIncremental) eval.unmake_move(P, O, sq, fl);
            }

            if (std::abs(child_sc) >= SCORE_ABORT) {
                aborted = true;
                return true;
            }
            const int sc = -child_sc;
            if (sc > best) {
                best = sc;
                best_sq = static_cast<uint8_t>(sq);
                if (best > alpha) {
                    ts.update_killer(ply, best_sq);
                    ts.update_countermove(ply, prev_sq, best_sq);
                    return true;
                }
            }
            return false;
        };

        uint64_t rem = moves;
        bool cut = false;
        constexpr uint64_t kCorners = 0x8100000000000081ULL;
        const uint8_t k0 = ts.killers[ply & 63][0];
        const uint8_t cm = (prev_sq < 64) ? ts.countermoves[ply & 1][prev_sq] : MOVE_NONE;
        int phase = 0;
        uint64_t cur_mask = 0ULL;
        for (;;) {
            int sq;
            if (cur_mask != 0ULL) {
                sq = bb::ctz(cur_mask);
                cur_mask &= (cur_mask - 1ULL);
            } else if (phase == 0) {
                ++phase;
                if (tt_m1 < 64 && ((rem >> tt_m1) & 1ULL)) { rem &= ~(1ULL << tt_m1); sq = tt_m1; }
                else continue;
            } else if (phase == 1) {
                ++phase;
                if (tt_m2 < 64 && ((rem >> tt_m2) & 1ULL)) { rem &= ~(1ULL << tt_m2); sq = tt_m2; }
                else continue;
            } else if (phase == 2) {
                ++phase;
                cur_mask = rem & kCorners;
                rem &= ~cur_mask;
                continue;
            } else if (phase == 3) {
                ++phase;
                if (k0 < 64 && ((rem >> k0) & 1ULL)) { rem &= ~(1ULL << k0); sq = k0; }
                else continue;
            } else if (phase == 4) {
                ++phase;
                if (cm < 64 && ((rem >> cm) & 1ULL)) { rem &= ~(1ULL << cm); sq = cm; }
                else continue;
            } else if (phase == 5) {
                ++phase;
                const uint64_t r1 = rem & (rem - 1ULL);
                const uint64_t r2 = r1 & (r1 - 1ULL);
                const uint64_t r3 = r2 & (r2 - 1ULL);
                if (r3 == 0ULL && rem != 0ULL) { cur_mask = rem; rem = 0ULL; continue; }
                break;
            } else {
                break;
            }
            const uint64_t fl = fctx.calc_flip_unchecked(sq);
            const uint64_t cP = O ^ fl;
            if (cP == 0ULL) {
                best = SCORE_MAX;
                best_sq = static_cast<uint8_t>(sq);
                cut = true;
                break;
            }
            const uint64_t cO = P ^ fl ^ (1ULL << sq);
            if constexpr (detail::needs_leaf_moves_v<Eval>) {
                tt_.prefetch(hash_board(cP, cO));
            }
            const uint64_t c_moves = bb::get_moves(cP, cO);
            if (search_child_d1(sq, fl, cP, cO, c_moves)) {
                cut = true;
                break;
            }
        }

        if (!cut && rem != 0ULL) {
            if (d2_search_rest<SingleThread>(P, O, rem, alpha, ply, empties, mpc_lvl, prev_sq,
                                             mpc_probe_depth, fctx, d2_st, cfg, eval, ts,
                                             best, best_sq, aborted)) {
                cut = true;
            }
        }
        if (aborted) return SCORE_ABORT;
        return best;
    }

    int pvs_depth2_nws(uint64_t P, uint64_t O, int alpha, int ply, int empties,
                       uint8_t mpc_lvl, const SearchConfig& cfg, Eval& eval,
                       detail::ThreadState& ts,
                       uint8_t prev_sq = MOVE_NONE, uint64_t pre_moves = ~0ULL,
                       uint8_t mpc_probe_depth = 0, uint64_t pre_key = 0ULL,
                       bool tt_already_probed = false,
                       uint8_t pre_tt_m1 = MOVE_NONE,
                       uint8_t pre_tt_m2 = MOVE_NONE) noexcept {
        return (cfg.num_threads <= 1)
            ? pvs_depth2_nws_impl<true>(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                          prev_sq, pre_moves, mpc_probe_depth, pre_key,
                                          tt_already_probed, pre_tt_m1, pre_tt_m2)
            : pvs_depth2_nws_impl<false>(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                           prev_sq, pre_moves, mpc_probe_depth, pre_key,
                                           tt_already_probed, pre_tt_m1, pre_tt_m2);
    }

    template <bool SingleThread>
    [[gnu::noinline]]
    bool d3_try_mid_mpc(uint64_t P, uint64_t O, uint64_t moves, uint64_t key,
                        int alpha, int beta, int ply, int empties,
                        uint8_t mpc_lvl, uint8_t mpc_probe_depth, float mpc_t_override,
                        bool cut_node, const SearchConfig& cfg, Eval& eval,
                        detail::ThreadState& ts, uint8_t& tt_m1, uint8_t& tt_m1_depth,
                        int& out_ret) noexcept {
        MpcEntry me{};
        if (!mpc_->get_entry(ply, 3, me)) return false;
        constexpr int ds = 1;
        const uint8_t base_mid_lvl = resolve_midgame_mpc_level(cfg);
        float cur_mid_t = (mpc_lvl < base_mid_lvl)
            ? std::max(cfg.mpc_t_base, MpcTable::selectivity_t(mpc_lvl))
            : cfg.mpc_t_base;
        if (mpc_t_override > 0.0f) {
            cur_mid_t = std::max(cur_mid_t, mpc_t_override);
        }
        cur_mid_t += cfg.mid_mpc_d3_t_offset;

        const float s_0_to_ds = mpc_->mid_sigma_units(ply, ds, 0);
        const int gate_pad = static_cast<int>(std::ceil(cfg.mid_mpc_gate_k * s_0_to_ds));
        bool pass_stage1 = true;
        const bool ua_active = cfg.use_ua_mpc && (cfg.ua_mpc_strength > 0.0f) && mpc_->has_ua(false);
        const bool asym_mid_mpc = cfg.cut_asym_mpc && (mpc_probe_depth == 0) && (cfg.cut_mpc_t_delta > 0.0f);
        const float t_mid_beta = asym_mid_mpc
            ? (cut_node ? std::max(0.35f, cur_mid_t - cfg.cut_mpc_t_delta) : cur_mid_t)
            : cur_mid_t;
        const float t_mid_alpha = asym_mid_mpc
            ? (cur_mid_t + cfg.cut_mpc_t_delta)
            : cur_mid_t;
        int margin = 0;
        int margin_beta = 0;
        int margin_alpha = 0;
        auto compute_margins = [&](uint16_t sig) noexcept {
            if (!asym_mid_mpc) {
                margin = mpc_->calc_margin(me, cur_mid_t, ply, empties, sig, cfg.mpc_dyn_t, cfg.mpc_dyn_t_slope);
                margin_beta = margin;
                margin_alpha = margin;
            } else {
                margin_beta  = mpc_->calc_margin(me, t_mid_beta,  ply, empties, sig, cfg.mpc_dyn_t, cfg.mpc_dyn_t_slope);
                margin_alpha = mpc_->calc_margin(me, t_mid_alpha, ply, empties, sig, cfg.mpc_dyn_t, cfg.mpc_dyn_t_slope);
                margin = std::min(margin_beta, margin_alpha);
            }
        };
        auto check_stage1_ua = [&](int eval_sc1, int base_margin) noexcept -> bool {
            const int min_m = static_cast<int>(std::floor(static_cast<float>(base_margin) * mpc_->ua_min_scale(false)));
            return (eval_sc1 >= beta)
                ? ((beta + min_m <= SCORE_MAX) && (eval_sc1 >= beta + min_m - gate_pad))
                : ((alpha - min_m >= -SCORE_MAX) && (eval_sc1 <= alpha - min_m + gate_pad));
        };

        eval::EvalOutput static_eo{0, 0};
        uint16_t leaf_sig_used = 0u;
        if constexpr (Eval::kHasSigma && detail::has_eval_score_only_v<Eval> && detail::has_eval_sigma_only_v<Eval>) {
            const int16_t sc_only = eval.evaluate_score_only(ply);
            static_eo = eval::EvalOutput{sc_only, 0u};
            if (!eval.use_sigma()) {
                leaf_sig_used = 0u;
                compute_margins(0u);
                if (ua_active && !check_stage1_ua(static_cast<int>(sc_only), margin)) {
                    pass_stage1 = false;
                }
            } else {
                const int eval_sc1 = static_cast<int>(sc_only);
                const float t_mid_min = asym_mid_mpc ? std::min(t_mid_beta, t_mid_alpha) : cur_mid_t;
                int min_margin = mpc_->calc_margin(me, t_mid_min, ply, empties, 1u, cfg.mpc_dyn_t, cfg.mpc_dyn_t_slope);
                if (ua_active) {
                    min_margin = static_cast<int>(std::floor(static_cast<float>(min_margin) * mpc_->ua_min_scale(false)));
                }
                const bool may_probe = (eval_sc1 >= beta)
                    ? ((beta + min_margin <= SCORE_MAX) && (eval_sc1 >= beta + min_margin - gate_pad))
                    : ((alpha - min_margin >= -SCORE_MAX) && (eval_sc1 <= alpha - min_margin + gate_pad));
                if (!may_probe) {
                    pass_stage1 = false;
                } else {
                    leaf_sig_used = eval.evaluate_sigma_only(ply);
                    static_eo.sigma = leaf_sig_used;
                    compute_margins(leaf_sig_used);
                }
            }
        } else {
            static_eo = eval.evaluate_with_moves(P, O, ply, moves);
            leaf_sig_used = Eval::kHasSigma ? static_eo.sigma : 0u;
            compute_margins(leaf_sig_used);
            if (ua_active && !check_stage1_ua(static_cast<int>(static_eo.score), margin)) {
                pass_stage1 = false;
            }
        }

        if (!pass_stage1) return false;

        if (ua_active) {
            const float ua_min = mpc_->ua_min_scale(false);
            const int eval_sc_chk = static_cast<int>(static_eo.score);
            const int m_chk = static_cast<int>(std::floor(
                static_cast<float>((eval_sc_chk >= beta) ? margin_beta : margin_alpha) * ua_min));
            const bool can_cut = (eval_sc_chk >= beta)
                ? ((beta + m_chk <= SCORE_MAX) && (eval_sc_chk >= beta + m_chk - gate_pad))
                : ((alpha - m_chk >= -SCORE_MAX) && (eval_sc_chk <= alpha - m_chk + gate_pad));
            if (!can_cut) return false;

            const float ua_scale_used = mpc_->calc_ua_scale(
                false, P, O,
                bb::popcount(moves), bb::popcount(bb::get_moves(O, P)),
                empties, static_eo.score, cfg.ua_mpc_strength);
            margin_beta  = static_cast<int>(std::ceil(static_cast<float>(margin_beta)  * ua_scale_used));
            margin_alpha = static_cast<int>(std::ceil(static_cast<float>(margin_alpha) * ua_scale_used));
            margin = std::min(margin_beta, margin_alpha);
        }

        const uint8_t next_probe_depth = static_cast<uint8_t>(mpc_probe_depth + 1);
        int mpc_ret = 0;
        bool mpc_done = false;
        const int eval_sc = static_cast<int>(static_eo.score);
        bool mpc_probed = false;

        if (eval_sc >= beta) {
            const int bound_b = beta + margin_beta;
            if (bound_b <= SCORE_MAX && eval_sc >= bound_b - gate_pad) {
                const int t_b = (me.a == 1.0f && me.b == 0.0f)
                    ? bound_b
                    : static_cast<int>(std::ceil((static_cast<float>(bound_b) - me.b) * me.inv_a));
                if (t_b <= SCORE_MAX) {
                    mpc_probed = true;
                    const int probe_b = std::clamp(t_b, -SCORE_MAX + 1, SCORE_MAX);
                    const int sc = pvs_depth1_nws(P, O, probe_b - 1, ply, empties, 0, cfg, eval, ts,
                                                  MOVE_NONE, moves, next_probe_depth);
                    if (std::abs(sc) >= SCORE_ABORT) {
                        mpc_ret = SCORE_ABORT;
                        mpc_done = true;
                    } else if (sc >= probe_b && MpcTable::predict_score(me, sc) >= bound_b) {
                        mpc_ret = beta;
                        mpc_done = true;
                    }
                }
            }
        } else {
            const int bound_a = alpha - margin_alpha;
            if (bound_a >= -SCORE_MAX && eval_sc <= bound_a + gate_pad) {
                const int t_a = (me.a == 1.0f && me.b == 0.0f)
                    ? bound_a
                    : static_cast<int>(std::floor((static_cast<float>(bound_a) - me.b) * me.inv_a));
                if (t_a >= -SCORE_MAX) {
                    mpc_probed = true;
                    const int probe_a = std::clamp(t_a, -SCORE_MAX, SCORE_MAX - 1);
                    const int sc = pvs_depth1_nws(P, O, probe_a, ply, empties, 0, cfg, eval, ts,
                                                  MOVE_NONE, moves, next_probe_depth);
                    if (std::abs(sc) >= SCORE_ABORT) {
                        mpc_ret = SCORE_ABORT;
                        mpc_done = true;
                    } else if (sc <= probe_a && MpcTable::predict_score(me, sc) <= bound_a) {
                        mpc_ret = alpha;
                        mpc_done = true;
                    }
                }
            }
        }

        if (mpc_done) {
            if (std::abs(mpc_ret) < SCORE_ABORT && cfg.mpc_tt_store && mpc_probe_depth == 0 && mpc_lvl > 0) {
                const int16_t lo = (mpc_ret >= beta)
                    ? static_cast<int16_t>(std::clamp(beta, -SCORE_MAX, SCORE_MAX))
                    : static_cast<int16_t>(-SCORE_INF);
                const int16_t hi = (mpc_ret >= beta)
                    ? static_cast<int16_t>(SCORE_INF)
                    : static_cast<int16_t>(std::clamp(alpha, -SCORE_MAX, SCORE_MAX));
                tt_store_fast(key, 3u, false, mpc_lvl, lo, hi, MOVE_NONE, gen_, SingleThread, 0);
            }
            out_ret = mpc_ret;
            return true;
        }
        if (mpc_probed && (tt_m1 == MOVE_NONE || tt_m1_depth < 1u)) {
            TTData ptd{};
            if (tt_probe_fast(key, ptd, SingleThread) && ptd.best_move < 64 && ((moves >> ptd.best_move) & 1ULL)) {
                tt_m1 = ptd.best_move;
                tt_m1_depth = ptd.is_exact ? 63u : ptd.depth;
            }
        }
        return false;
    }

    // E37-C: Flat specialized depth==3 non-PV NWS midgame search (0-bit identical to pvs() depth==3)
    template <bool SingleThread>
    [[gnu::noinline]]
    int pvs_depth3_nws_impl(uint64_t P, uint64_t O, int alpha, int ply, int empties,
                            uint8_t mpc_lvl, const SearchConfig& cfg, Eval& eval,
                            detail::ThreadState& ts,
                            uint8_t prev_sq = MOVE_NONE, uint64_t pre_moves = ~0ULL,
                            uint8_t mpc_probe_depth = 0, float mpc_t_override = 0.0f,
                            uint64_t pre_key = 0ULL, bool cut_node = false,
                            bool tt_already_probed = false,
                            uint8_t pre_tt_m1 = MOVE_NONE,
                            uint8_t pre_tt_m2 = MOVE_NONE,
                            uint8_t pre_tt_m1_depth = 0) noexcept {
        const uint64_t nodes_before = ts.nodes;
        ++ts.nodes;
        if (check_abort_fast(ts.abort, ts.nodes)) return SCORE_ABORT;

        const int beta = alpha + 1;
        const uint64_t key = (pre_key != 0ULL) ? pre_key : hash_board(P, O);

        uint8_t tt_m1 = pre_tt_m1;
        uint8_t tt_m2 = pre_tt_m2;
        uint8_t tt_m1_depth = pre_tt_m1_depth;

        if (!tt_already_probed && pre_moves != 0ULL) {
            TTData td{};
            if (tt_probe_fast(key, td, SingleThread)) {
                tt_m1 = td.best_move;
                tt_m2 = td.second_move;
                if (tt_m1 < 64) {
                    tt_m1_depth = td.is_exact ? 63u : td.depth;
                }
                if (td.is_exact && td.mpc_level == 0 && td.depth >= empties) {
                    const int lo = (td.score_lo <= -SCORE_INF) ? -SCORE_INF : static_cast<int>(td.score_lo) * SCORE_UNIT;
                    const int hi = (td.score_hi >=  SCORE_INF) ?  SCORE_INF : static_cast<int>(td.score_hi) * SCORE_UNIT;
                    if (lo >= beta) return lo;
                    if (hi <= alpha) return hi;
                    if (lo == hi) return lo;
                } else if (!td.is_exact && td.depth >= 3 && td.mpc_level <= mpc_lvl) {
                    if (td.score_lo >= beta) return td.score_lo;
                    if (td.score_hi <= alpha) return td.score_hi;
                    if (td.mpc_level == mpc_lvl && td.score_lo == td.score_hi) return td.score_lo;
                }
            }
        }

        uint64_t moves = (pre_moves != ~0ULL) ? pre_moves : bb::get_moves(P, O);
        if (__builtin_expect(moves == 0ULL, 0)) {
            const uint64_t opp_moves = bb::get_moves(O, P);
            if (opp_moves == 0ULL) {
                return final_disc_diff(P, O) * SCORE_UNIT;
            }
            if constexpr (Eval::kIncremental) {
                eval.make_pass();
            }
            const int sc = pvs_depth3_nws_impl<SingleThread>(
                O, P, -beta, ply, empties, mpc_lvl, cfg, eval, ts,
                MOVE_NONE, opp_moves, mpc_probe_depth, mpc_t_override, 0ULL, !cut_node);
            if constexpr (Eval::kIncremental) {
                eval.unmake_pass();
            }
            if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
            return -sc;
        }

        uint8_t  pre_tt_m1_sq  = MOVE_NONE;
        uint64_t pre_tt_m1_fl  = 0ULL;
        uint64_t pre_tt_m1_cP  = 0ULL;
        uint64_t pre_tt_m1_cO  = 0ULL;
        uint64_t pre_tt_m1_key = 0ULL;
        if (cfg.d2_tt_probe && tt_m1 < 64 && ((moves >> tt_m1) & 1ULL)) {
            pre_tt_m1_sq  = tt_m1;
            pre_tt_m1_fl  = bb::calc_flip_unchecked(P, O, tt_m1);
            pre_tt_m1_cP  = O ^ pre_tt_m1_fl;
            pre_tt_m1_cO  = P ^ pre_tt_m1_fl ^ (1ULL << tt_m1);
            pre_tt_m1_key = hash_board(pre_tt_m1_cP, pre_tt_m1_cO);
            tt_.prefetch(pre_tt_m1_key);
        }

        // Midgame d=3 -> ds=1 MPC (0-bit identical to pvs() depth==3)
        if (cfg.mid_mpc_d3 && mpc_lvl > 0 && cfg.mpc_enabled && mpc_ != nullptr &&
            std::abs(alpha) < SCORE_MAX && std::abs(beta) < SCORE_MAX) {
            int mpc_ret = 0;
            if (d3_try_mid_mpc<SingleThread>(P, O, moves, key, alpha, beta, ply, empties,
                                             mpc_lvl, mpc_probe_depth, mpc_t_override, cut_node,
                                             cfg, eval, ts, tt_m1, tt_m1_depth, mpc_ret)) {
                return mpc_ret;
            }
        }

        const int a0 = alpha;
        const int b0 = beta;
        int best = -SCORE_INF;
        uint8_t best_sq = MOVE_NONE;
        uint64_t failed_mask = 0ULL;
        int num_failed = 0;

        auto eval_d3_child = [&](int sq, uint64_t fl, uint64_t cP, uint64_t cO,
                                 uint64_t c_moves, int cur_alpha,
                                 uint64_t known_child_key = 0ULL) -> int {
            const uint8_t sq8 = static_cast<uint8_t>(sq);
            const int child_alpha = -cur_alpha - 1;
            const int child_beta  = -cur_alpha;
            const int child_empties = empties - 1;
            bool child_tt_hit = false;
            int child_tt_sc = 0;
            uint8_t c_tt_m1 = MOVE_NONE, c_tt_m2 = MOVE_NONE;
            uint64_t child_key = known_child_key;
            const bool pre_d2_probe = (cfg.d2_tt_probe && c_moves != 0ULL);
            if (pre_d2_probe) {
                if (child_key == 0ULL) child_key = hash_board(cP, cO);
                TTData ctd{};
                if (tt_probe_fast(child_key, ctd, SingleThread)) {
                    c_tt_m1 = ctd.best_move;
                    c_tt_m2 = ctd.second_move;
                    if (ctd.is_exact && ctd.mpc_level == 0 && ctd.depth >= child_empties) {
                        const int lo = (ctd.score_lo <= -SCORE_INF) ? -SCORE_INF : static_cast<int>(ctd.score_lo) * SCORE_UNIT;
                        const int hi = (ctd.score_hi >=  SCORE_INF) ?  SCORE_INF : static_cast<int>(ctd.score_hi) * SCORE_UNIT;
                        if (lo >= child_beta)       { child_tt_hit = true; child_tt_sc = lo; }
                        else if (hi <= child_alpha) { child_tt_hit = true; child_tt_sc = hi; }
                        else if (lo == hi)          { child_tt_hit = true; child_tt_sc = lo; }
                    } else if (!ctd.is_exact && ctd.depth >= 2 && ctd.mpc_level <= mpc_lvl) {
                        if (ctd.score_lo >= child_beta)                                    { child_tt_hit = true; child_tt_sc = ctd.score_lo; }
                        else if (ctd.score_hi <= child_alpha)                              { child_tt_hit = true; child_tt_sc = ctd.score_hi; }
                        else if (ctd.mpc_level == mpc_lvl && ctd.score_lo == ctd.score_hi) { child_tt_hit = true; child_tt_sc = ctd.score_lo; }
                    }
                }
            }
            if (child_tt_hit) {
                ++ts.nodes;
                if (check_abort_fast(ts.abort, ts.nodes)) return SCORE_ABORT;
                return -child_tt_sc;
            }
            if constexpr (Eval::kIncremental) {
                eval.make_move(P, O, sq, fl);
            }
            const int sc = pvs_depth2_nws_impl<SingleThread>(
                cP, cO, child_alpha, ply + 1, child_empties, mpc_lvl, cfg, eval, ts,
                sq8, c_moves, mpc_probe_depth, child_key,
                pre_d2_probe, c_tt_m1, c_tt_m2);
            if constexpr (Eval::kIncremental) {
                eval.unmake_move(P, O, sq, fl);
            }
            if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
            return -sc;
        };

        const bb::FlipContextHybrid fctx(P, O);
        struct D3Move {
            uint64_t fl;
            uint64_t c_moves;
            int      ord;
            uint8_t  sq;
        };
        D3Move list[MAX_MOVES];
        int n = 0;
        bool need_list = false;

        // Phase 0: tt_m1, Phase 1: tt_m2, Phase 2: single move or sorted list
        int phase = 0;
        int list_i = 0;
        uint64_t list0_key = 0ULL;
        for (;;) {
            int sq;
            uint64_t fl, cP, cO, c_moves;
            uint64_t child_known_key = 0ULL;
            if (phase < 2) {
                const uint8_t msq = (phase == 0) ? tt_m1 : tt_m2;
                const bool use_pre = (phase == 0 && msq == pre_tt_m1_sq && msq < 64);
                ++phase;
                if (msq >= 64 || ((moves >> msq) & 1ULL) == 0ULL) continue;
                moves &= ~(1ULL << msq);
                sq = msq;
                if (use_pre) {
                    fl = pre_tt_m1_fl;
                    cP = pre_tt_m1_cP;
                    cO = pre_tt_m1_cO;
                    child_known_key = pre_tt_m1_key;
                } else {
                    fl = fctx.calc_flip_unchecked(sq);
                    cP = O ^ fl;
                    cO = P ^ fl ^ (1ULL << sq);
                }
                if (cP == 0ULL) {
                    tt_store_fast(key, 3u, false, mpc_lvl,
                                  static_cast<int16_t>(SCORE_MAX), static_cast<int16_t>(SCORE_INF),
                                  static_cast<uint8_t>(sq), gen_, SingleThread);
                    return SCORE_MAX;
                }
                c_moves = ~0ULL;
            } else if (phase == 2) {
                ++phase;
                if (moves == 0ULL) break;
                if ((moves & (moves - 1ULL)) == 0ULL) {
                    sq = bb::ctz(moves);
                    fl = fctx.calc_flip_unchecked(sq);
                    cP = O ^ fl;
                    if (cP == 0ULL) {
                        tt_store_fast(key, 3u, false, mpc_lvl,
                                      static_cast<int16_t>(SCORE_MAX), static_cast<int16_t>(SCORE_INF),
                                      static_cast<uint8_t>(sq), gen_, SingleThread);
                        return SCORE_MAX;
                    }
                    cO = P ^ fl ^ (1ULL << sq);
                    c_moves = ~0ULL;
                } else {
                    need_list = true;
                    const uint8_t k0 = ts.killers[ply & 63][0];
                    const uint8_t k1 = ts.killers[ply & 63][1];
                    const uint8_t cm = (prev_sq < 64) ? ts.countermoves[ply & 1][prev_sq] : MOVE_NONE;
                    const int cmh_q4 = (cfg.cmh_scale > 0.0f && prev_sq < 64)
                        ? static_cast<int>(std::lround(static_cast<double>(cfg.cmh_scale) * 16.0)) : 0;
                    uint64_t m = moves;
                    while (m) {
                        const int msq = bb::ctz(m);
                        m &= (m - 1ULL);
                        const uint64_t mfl = fctx.calc_flip_unchecked(msq);
                        const uint64_t mcP = O ^ mfl;
                        if (mcP == 0ULL) {
                            tt_store_fast(key, 3u, false, mpc_lvl,
                                          static_cast<int16_t>(SCORE_MAX), static_cast<int16_t>(SCORE_INF),
                                          static_cast<uint8_t>(msq), gen_, SingleThread);
                            return SCORE_MAX;
                        }
                        const uint64_t mcO = P ^ mfl ^ (1ULL << msq);
                        const uint64_t mc_moves = bb::get_moves(mcP, mcO);
                        const int opp_wmob = bb::popcount(mc_moves) + bb::popcount_corners(mc_moves);
                        const int kc_bonus = (msq == k0) ? 48 : ((msq == k1) ? 32 : ((msq == cm) ? 24 : 0));
                        const int cmh_val = (cmh_q4 > 0)
                            ? ((static_cast<int>(ts.cmh[ply & 1][prev_sq][msq]) * cmh_q4) >> 4) : 0;
                        int ord = ts.history[ply & 1][msq] + detail::STATIC_SQ_BONUS[msq]
                                - opp_wmob * 16 + kc_bonus + cmh_val;
                        if (ts.tid > 0) {
                            ord += ((msq * 5 + ts.tid * 11) & 15);
                        }
                        list[n++] = D3Move{mfl, mc_moves, ord, static_cast<uint8_t>(msq)};
                    }
                    int best_d3 = 0;
                    for (int j = 1; j < n; ++j) {
                        if (list[j].ord > list[best_d3].ord) best_d3 = j;
                    }
                    if (best_d3 != 0) std::swap(list[0], list[best_d3]);
                    if (cfg.d2_tt_probe && list[0].c_moves != 0ULL) {
                        const uint64_t l0_cP = O ^ list[0].fl;
                        const uint64_t l0_cO = P ^ list[0].fl ^ (1ULL << list[0].sq);
                        list0_key = hash_board(l0_cP, l0_cO);
                        tt_.prefetch(list0_key);
                    }
                    continue;
                }
            } else {
                if (!need_list || list_i >= n) break;
                if (list_i > 0) {
                    int best_idx = list_i;
                    for (int j = list_i + 1; j < n; ++j) {
                        if (list[j].ord > list[best_idx].ord) best_idx = j;
                    }
                    if (best_idx != list_i) std::swap(list[list_i], list[best_idx]);
                } else {
                    child_known_key = list0_key;
                }
                const auto& dm = list[list_i++];
                sq = dm.sq;
                fl = dm.fl;
                cP = O ^ fl;
                cO = P ^ fl ^ (1ULL << sq);
                c_moves = dm.c_moves;
            }

            const int sc = eval_d3_child(sq, fl, cP, cO, c_moves, alpha, child_known_key);
            if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
            const uint8_t sq8 = static_cast<uint8_t>(sq);
            if (sc > best) {
                best = sc;
                best_sq = sq8;
                if (best > alpha) {
                    alpha = best;
                    if (alpha >= beta || best >= SCORE_MAX) {
                        ts.update_killer(ply, sq8);
                        ts.update_history(ply, sq8, 3, true);
                        for (uint64_t fm = failed_mask; fm; fm &= (fm - 1ULL)) {
                            ts.update_history(ply, static_cast<uint8_t>(bb::ctz(fm)), 3, false);
                        }
                        ts.update_countermove(ply, prev_sq, sq8);
                        if (cfg.cmh_scale > 0.0f && prev_sq < 64) {
                            ts.update_cmh(ply, prev_sq, sq8, 3, true);
                            for (uint64_t fm = failed_mask; fm; fm &= (fm - 1ULL)) {
                                ts.update_cmh(ply, prev_sq, static_cast<uint8_t>(bb::ctz(fm)), 3, false);
                            }
                        }
                        break;
                    }
                }
            }
            if (num_failed < 32) {
                ++num_failed;
                failed_mask |= (1ULL << sq8);
            }
            if (phase == 3 && !need_list) break;
        }

        const int16_t store_lo = (best > a0)
                                     ? static_cast<int16_t>(std::clamp(best, -SCORE_MAX, SCORE_MAX))
                                     : static_cast<int16_t>(-SCORE_INF);
        const int16_t store_hi = (best < b0)
                                     ? static_cast<int16_t>(std::clamp(best, -SCORE_MAX, SCORE_MAX))
                                     : static_cast<int16_t>(SCORE_INF);
        const uint8_t store_cost = encode_tt_cost(ts.nodes - nodes_before);
        tt_store_fast(key, 3u, false, mpc_lvl, store_lo, store_hi, best_sq, gen_, SingleThread, store_cost);
        return best;
    }

    int pvs_depth3_nws(uint64_t P, uint64_t O, int alpha, int ply, int empties,
                       uint8_t mpc_lvl, const SearchConfig& cfg, Eval& eval,
                       detail::ThreadState& ts,
                       uint8_t prev_sq = MOVE_NONE, uint64_t pre_moves = ~0ULL,
                       uint8_t mpc_probe_depth = 0, float mpc_t_override = 0.0f,
                       uint64_t pre_key = 0ULL, bool cut_node = false) noexcept {
        return (cfg.num_threads <= 1)
            ? pvs_depth3_nws_impl<true>(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                          prev_sq, pre_moves, mpc_probe_depth, mpc_t_override,
                                          pre_key, cut_node)
            : pvs_depth3_nws_impl<false>(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                           prev_sq, pre_moves, mpc_probe_depth, mpc_t_override,
                                           pre_key, cut_node);
    }

    [[gnu::noinline]]
    int pvs_eg_mo_legacy_eval(uint64_t P, uint64_t O, uint64_t cP, uint64_t cO,
                              int sq, uint64_t fl, int empties,
                              const eval::EndgameMoEval::D1State& eg_mo_st,
                              bool use_v2) const noexcept {
        return use_v2
            ? mo_eval_->evaluate_d1_child(eg_mo_st, sq, fl, empties - 1)
            : mo_eval_->evaluate(cP, cO, empties - 1);
        (void)P; (void)O;
    }

    [[gnu::noinline]]
    void pvs_eg_1ply_mo_refine(uint64_t P, uint64_t O, int n, int alpha, int beta,
                               int empties, const SearchConfig& cfg, detail::ThreadState& ts,
                               detail::ThreadState::OrderedMove* list,
                               const eval::EndgameMoEval::MoState3* child_mo3,
                               const int16_t* base_arr, uint8_t* idx_arr) const noexcept {
        const int top_k = std::min(n, std::max(1, cfg.eg_1ply_top_k));
        for (int i = 0; i < n; ++i) idx_arr[i] = static_cast<uint8_t>(i);
        for (int k = 0; k < top_k; ++k) {
            int best_j = k;
            for (int j = k + 1; j < n; ++j) {
                if (list[idx_arr[j]].order_score > list[idx_arr[best_j]].order_score) {
                    best_j = j;
                }
            }
            if (best_j != k) std::swap(idx_arr[k], idx_arr[best_j]);
        }
        const int32_t sort_alpha_eg = static_cast<int32_t>(std::max(-SCORE_MAX, -beta - 384));
        const int32_t sort_beta_eg  = static_cast<int32_t>(std::min(SCORE_MAX, -alpha + 384));
        int32_t best_opp_eval = SCORE_INF;
        for (int k = 0; k < top_k; ++k) {
            const int idx = idx_arr[k];
            const uint64_t fl = list[idx].fl;
            const uint64_t cP = O ^ fl;
            const uint64_t cO = P ^ fl ^ (1ULL << list[idx].sq);
            const int32_t dyn_beta_eg = (best_opp_eval < SCORE_INF - 512)
                ? std::min(sort_beta_eg, best_opp_eval + 384)
                : sort_beta_eg;
            const int32_t child_eval1 = detail::shallow_mo_1ply_ab_v3(
                cP, cO, list[idx].c_moves, empties - 1,
                mo_eval_.get(), child_mo3[idx], sort_alpha_eg, dyn_beta_eg, ts.nodes
            );
            if (child_eval1 < best_opp_eval) best_opp_eval = child_eval1;
            int ord = -static_cast<int>(child_eval1) + (base_arr[idx] >> 2);
            if (ts.tid > 0) {
                ord += ((list[idx].sq * 5 + ts.tid * 11) & 15);
            }
            list[idx].order_score = ord;
        }
    }

    template <bool IsPV>
    [[gnu::noinline]]
    void pvs_mid_1ply_mo_refine(uint64_t P, uint64_t O, int n, int ply, int child_beta_cut,
                                const SearchConfig& cfg, detail::ThreadState& ts,
                                detail::ThreadState::OrderedMove* list,
                                const eval::EndgameMoEval::MoState3* child_mo3,
                                const int16_t* base_arr, uint8_t* idx_arr) const noexcept {
        const int top_k = (cfg.mo_1ply_top_k > 0)
            ? std::min(n, cfg.mo_1ply_top_k + (IsPV ? 1 : 0))
            : n;
        for (int i = 0; i < n; ++i) idx_arr[i] = static_cast<uint8_t>(i);
        for (int k = 0; k < top_k; ++k) {
            int best_j = k;
            for (int j = k + 1; j < n; ++j) {
                if (list[idx_arr[j]].order_score > list[idx_arr[best_j]].order_score) {
                    best_j = j;
                }
            }
            if (best_j != k) std::swap(idx_arr[k], idx_arr[best_j]);
        }
        int best_parent_eval = -SCORE_INF;
        for (int k = 0; k < top_k; ++k) {
            const int idx = idx_arr[k];
            const uint64_t fl = list[idx].fl;
            const uint64_t cP = O ^ fl;
            const uint64_t cO = P ^ fl ^ (1ULL << list[idx].sq);
            const int dyn_beta_cut = (best_parent_eval > -SCORE_INF + 512)
                ? std::min(child_beta_cut, -best_parent_eval + 384)
                : child_beta_cut;
            const int child_eval = eval_1ply_mo_mid3(
                cP, cO, list[idx].c_moves, ply + 1,
                dyn_beta_cut, child_mo3[idx], *mid_mo_eval_, ts
            );
            if (-child_eval > best_parent_eval) {
                best_parent_eval = -child_eval;
            }
            int ord = (1 << 20) - child_eval + (base_arr[idx] >> 2);
            if (ts.tid > 0) {
                ord += ((list[idx].sq * 5 + ts.tid * 11) & 15);
            }
            list[idx].order_score = ord;
        }
    }

    template <bool IsPV>
    [[gnu::noinline]]
    void pvs_prepare_moves_legacy_ord(uint64_t P, uint64_t O, int n, int depth, int alpha,
                                      int ply, int empties, bool use_eval_mo, bool use_eg_mo,
                                      bool use_eg_mo_v2, bool use_1ply_mo, uint8_t prev_sq,
                                      const SearchConfig& cfg, const Eval& eval,
                                      detail::ThreadState& ts,
                                      detail::ThreadState::PlyScratch& scratch) const noexcept {
        auto* const list     = scratch.list;
        auto* const base_arr = scratch.base_arr;
        auto* const idx_arr  = scratch.idx_arr;
        const int sort_alpha = std::max(-SCORE_MAX, alpha - 384);
        const int child_beta_cut = -sort_alpha;
        const int cmh_q4 = (cfg.cmh_scale > 0.0f && prev_sq < 64)
            ? static_cast<int>(std::lround(static_cast<double>(cfg.cmh_scale) * 16.0)) : 0;

        eval::EndgameMoEval::D1State eg_mo_st{};
        if (use_eg_mo_v2) {
            eval::EndgameMoEval::prepare_d1_state(P, O, eg_mo_st);
        }
        [[maybe_unused]] detail::pre_inv_state_t<Eval> mo_st{};
        [[maybe_unused]] detail::pre_inv_state_t<Eval> mo_d2_st{};
        if constexpr (detail::has_d2_to_d1_v<Eval> && detail::has_mo_delta_v<Eval>) {
            if (use_1ply_mo) {
                eval.prepare_d1_state(mo_st);
                eval.prepare_d2_state(mo_d2_st);
            } else if (use_eval_mo && !use_eg_mo) {
                eval.prepare_d1_state(mo_st);
            }
        } else if constexpr (detail::has_reg_diff_v<Eval>) {
            if (use_eval_mo && !use_eg_mo) {
                eval.prepare_d1_state(mo_st);
            }
        }

        for (int i = 0; i < n; ++i) {
            const uint8_t sq = list[i].sq;
            const uint64_t fl = list[i].fl;
            const uint64_t cP = O ^ fl;
            const uint64_t cO = P ^ fl ^ (1ULL << sq);
            const int base = base_arr[i];
            const int cmh_val = (cmh_q4 > 0)
                ? ((static_cast<int>(ts.cmh[ply & 1][prev_sq][sq]) * cmh_q4) >> 4) : 0;
            int ord;
            if (use_eval_mo) {
                if (use_eg_mo) {
                    const int child_eval = pvs_eg_mo_legacy_eval(P, O, cP, cO, sq, fl, empties, eg_mo_st, use_eg_mo_v2);
                    ord = -child_eval + (base >> 2) + (cmh_val >> 1);
                } else if constexpr (detail::has_mo_delta_v<Eval>) {
                    const int child_eval = eval.eval_mo_delta_neon(mo_st, sq, fl, ply + 1);
                    ord = -child_eval + (base >> 2) + (cmh_val >> 1);
                } else if constexpr (detail::has_reg_diff_v<Eval>) {
                    const int child_eval = eval.eval_linear64_delta_neon(mo_st, sq, fl, ply + 1);
                    ord = -child_eval + (base >> 2) + (cmh_val >> 1);
                } else {
                    ord = base + cmh_val;
                }
            } else {
                ord = base + cmh_val;
            }
            if (ts.tid > 0) {
                ord += ((sq * 5 + ts.tid * 11) & 15);
            }
            list[i].order_score = ord;
        }

        if (use_1ply_mo) {
            const int top_k = (cfg.mo_1ply_top_k > 0)
                ? std::min(n, cfg.mo_1ply_top_k + (IsPV ? 1 : 0))
                : n;
            for (int i = 0; i < n; ++i) idx_arr[i] = static_cast<uint8_t>(i);
            for (int k = 0; k < top_k; ++k) {
                int best_j = k;
                for (int j = k + 1; j < n; ++j) {
                    if (list[idx_arr[j]].order_score > list[idx_arr[best_j]].order_score) best_j = j;
                }
                if (best_j != k) std::swap(idx_arr[k], idx_arr[best_j]);
            }
            int best_parent_eval = -SCORE_INF;
            for (int k = 0; k < top_k; ++k) {
                const int idx = idx_arr[k];
                const uint64_t fl = list[idx].fl;
                const uint64_t cP = O ^ fl;
                const uint64_t cO = P ^ fl ^ (1ULL << list[idx].sq);
                const int dyn_beta_cut = (best_parent_eval > -SCORE_INF + 512)
                    ? std::min(child_beta_cut, -best_parent_eval + 384)
                    : child_beta_cut;
                int child_eval = 0;
                if constexpr (detail::has_d2_to_d1_v<Eval> && detail::has_mo_delta_v<Eval>) {
                    detail::pre_inv_state_t<Eval> child_d1_st{};
                    eval.compute_d2_to_d1_state(mo_d2_st, list[idx].sq, fl, child_d1_st);
                    child_eval = eval_1ply_mo_nott(
                        cP, cO, list[idx].c_moves, ply + 1,
                        dyn_beta_cut, child_d1_st, eval, ts
                    );
                }
                if (-child_eval > best_parent_eval) best_parent_eval = -child_eval;
                int ord = (1 << 20) - child_eval + (base_arr[idx] >> 2);
                if (ts.tid > 0) ord += ((list[idx].sq * 5 + ts.tid * 11) & 15);
                list[idx].order_score = ord;
            }
            for (int k = top_k; k < n; ++k) {
                list[idx_arr[k]].order_score -= (1 << 20);
            }
        }
        (void)depth;
    }

    template <bool SingleThread, bool IsPV>
    [[gnu::noinline]]
    int pvs_prepare_moves(uint64_t P, uint64_t O, uint64_t moves, uint64_t key,
                          uint64_t nodes_before, int depth, int alpha, int beta,
                          int ply, int empties, uint8_t mpc_lvl, uint8_t prev_sq,
                          uint8_t mpc_probe_depth, bool do_etc, bool child_needs_mo3,
                          bool& has_inv_mo3, eval::EndgameMoEval::MoState3& inv_mo3,
                          const eval::EndgameMoEval::MoState3* pre_mo3,
                          const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                          detail::ThreadState::PlyScratch& scratch,
                          int& best, uint8_t& best_sq, int& move_index,
                          bool& out_has_child_mo3, int& out_imm_score) noexcept {
        const bool use_eval_mo = (depth >= 4);
        auto* const list      = scratch.list;
        auto* const child_mo3 = scratch.child_mo3;
        auto* const etc_bonus = scratch.etc_bonus;
        auto* const base_arr  = scratch.base_arr;
        auto* const idx_arr   = scratch.idx_arr;

        [[maybe_unused]] auto calc_two_wmob_plus_wpot = [](uint64_t c_moves, uint64_t cP, uint64_t cO) noexcept -> int {
            const uint64_t pot = bb::get_potential_mobility_bb(cP, cO);
#if defined(__ARM_NEON) || defined(__aarch64__)
            const uint64x2_t v = vcombine_u64(vcreate_u64(c_moves), vcreate_u64(pot));
            const uint16x8_t p16 = vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u64(v)));
            const uint32x4_t p32 = vpaddlq_u16(p16);
            const uint64x2_t p64 = vpaddlq_u32(p32);
            const int m_cnt = static_cast<int>(vgetq_lane_u64(p64, 0));
            const int p_cnt = static_cast<int>(vgetq_lane_u64(p64, 1));
            return (m_cnt + bb::popcount_corners(c_moves)) * 2 + (p_cnt + bb::popcount_corners(pot));
#else
            return (bb::popcount(c_moves) + bb::popcount_corners(c_moves)) * 2
                 + (bb::popcount(pot) + bb::popcount_corners(pot));
#endif
        };

        const bool mid_mo_ready = (mid_mo_eval_ != nullptr && mid_mo_eval_->is_valid());
        const bool eg_mo_v3_ready = (mo_eval_ != nullptr && mo_eval_->loaded && mo_eval_->is_v3());
        const bool use_eg_fast = (depth >= empties && eg_mo_v3_ready &&
                                  !(mpc_probe_depth == 0 && (IsPV ? (empties >= 20) : (empties >= cfg.eg_1ply_min_empties && alpha > -SCORE_MAX + 512))));
        const bool use_mid_fast = (depth < empties && depth < (IsPV ? 9 : 10) && (!use_eval_mo || mid_mo_ready));
        if (!do_etc && (use_eg_fast || use_mid_fast)) {
            const uint8_t k0 = ts.killers[ply & 63][0];
            const uint8_t k1 = ts.killers[ply & 63][1];
            const uint8_t cm = (prev_sq < 64) ? ts.countermoves[ply & 1][prev_sq] : MOVE_NONE;
            const bool use_mo3 = use_eval_mo;
            out_has_child_mo3 = use_mo3;
            const bool need_store_child_mo3 = use_mo3 && child_needs_mo3;
            if (use_mo3 && !has_inv_mo3) {
                const auto cur_mo3 = (pre_mo3 != nullptr)
                    ? *pre_mo3
                    : eval::EndgameMoEval::init_state_v3(P, O);
                inv_mo3 = eval::EndgameMoEval::invert_v3(cur_mo3);
                has_inv_mo3 = true;
            }
            const int8_t* mo_w = use_mo3
                ? (use_eg_fast ? mo_eval_->stage_weights_v3(empties - 1) : mid_mo_eval_->stage_weights(ply + 1))
                : nullptr;
            const int32_t mo_b = use_mo3
                ? (use_eg_fast ? mo_eval_->stage_bias_v3(empties - 1) : mid_mo_eval_->stage_bias(ply + 1))
                : 0;
            const int cmh_q4 = (cfg.cmh_scale > 0.0f && prev_sq < 64)
                ? ((cfg.cmh_scale == 1.0f) ? 16 : static_cast<int>(std::lround(static_cast<double>(cfg.cmh_scale) * 16.0)))
                : 0;
            const int* const hist_ply = ts.history[ply & 1].data();
            const int16_t* const cmh_row  = (cmh_q4 > 0) ? ts.cmh[ply & 1][prev_sq].data() : nullptr;

            int n = 0;
            int best_0 = 0;
            int best_ord = std::numeric_limits<int>::min();
            const bb::FlipContextHybrid fctx(P, O);
            uint64_t m = moves;
            while (m) {
                const int sq = bb::ctz(m);
                m &= (m - 1);
                const uint64_t fl = fctx.calc_flip_unchecked(sq);
                const uint64_t cP = O ^ fl;
                if (cP == 0ULL) {
                    tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                                  static_cast<int16_t>(SCORE_MAX), static_cast<int16_t>(SCORE_INF),
                                  static_cast<uint8_t>(sq), gen_, SingleThread);
                    out_imm_score = SCORE_MAX;
                    return -1;
                }
                const uint64_t cO = P ^ fl ^ (1ULL << sq);
                const uint64_t c_moves = bb::get_moves(cP, cO);
                const int kc_bonus = (sq == k0) ? 48 : ((sq == k1) ? 32 : ((sq == cm) ? 24 : 0));
#if P2C_MID_SKIP_POT_MOB
                const int opp_wmob = bb::popcount(c_moves) + bb::popcount_corners(c_moves);
                const int mob_pen = use_mo3 ? (opp_wmob * 24) : (opp_wmob * 16);
#else
                const int mob_pen = (depth >= 5)
                    ? (calc_two_wmob_plus_wpot(c_moves, cP, cO) * 12)
                    : ((bb::popcount(c_moves) + bb::popcount_corners(c_moves)) * 16);
#endif
                const int base = hist_ply[sq] + detail::STATIC_SQ_BONUS[sq] - mob_pen + kc_bonus;
                const int cmh_val = (cmh_row != nullptr)
                    ? ((static_cast<int>(cmh_row[sq]) * cmh_q4) >> 4) : 0;
                int ord;
                if (use_mo3) {
                    const auto c_st = eval::EndgameMoEval::step_from_inv_v3(inv_mo3, sq, fl);
                    if (need_store_child_mo3) child_mo3[n] = c_st;
                    const int child_eval = eval::EndgameMoEval::evaluate_state_v3_with_ptr(c_st, mo_w, mo_b);
                    ord = -child_eval + (base >> 2) + (cmh_val >> 1);
                } else {
                    ord = base + cmh_val;
                }
                if (ts.tid > 0) {
                    ord += ((sq * 5 + ts.tid * 11) & 15);
                }
                list[n].fl = fl;
                list[n].c_moves = c_moves;
                list[n].key = 0ULL;
                list[n].order_score = ord;
                list[n].sq = static_cast<uint8_t>(sq);
                scratch.ord[n] = static_cast<uint8_t>(n);
                scratch.sort_key[n] = (static_cast<uint64_t>(static_cast<uint32_t>(ord) ^ 0x80000000u) << 32) | static_cast<uint64_t>(n);
                if (ord > best_ord) {
                    best_ord = ord;
                    best_0 = n;
                }
                ++n;
            }
            if (n <= 0) {
                out_has_child_mo3 = false;
                return 0;
            }
            if (best_0 != 0) {
                std::swap(scratch.ord[0], scratch.ord[best_0]);
                std::swap(scratch.sort_key[0], scratch.sort_key[best_0]);
            }
            if (depth >= 2 && (empties > 16 || depth < empties)) {
                const uint64_t bfl = list[best_0].fl;
                const uint64_t bcP = O ^ bfl;
                const uint64_t bcO = P ^ bfl ^ (1ULL << list[best_0].sq);
                const uint64_t bck = hash_board(bcP, bcO);
                list[best_0].key = bck;
                tt_.prefetch(bck);
            }
            return n;
        }

        int n = 0;
        const bb::FlipContextHybrid fctx(P, O);
        uint64_t m = moves;
        while (m) {
            const int sq = bb::ctz(m);
            m &= (m - 1);
            const uint64_t fl = fctx.calc_flip_unchecked(sq);
            const uint64_t cP = O ^ fl;
            if (cP == 0ULL) {
                tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                              static_cast<int16_t>(SCORE_MAX), static_cast<int16_t>(SCORE_INF),
                              static_cast<uint8_t>(sq), gen_, SingleThread);
                out_imm_score = SCORE_MAX;
                return -1;
            }
            const uint64_t cO = P ^ fl ^ (1ULL << sq);
            uint64_t ck = 0ULL;
            if (do_etc) {
                ck = hash_board(cP, cO);
                tt_.prefetch(ck);
                etc_bonus[n] = 0;
            }
            list[n].fl  = fl;
            list[n].key = ck;
            list[n].sq  = static_cast<uint8_t>(sq);
            ++n;
        }

        if (do_etc) {
            const int c_depth   = depth - 1;
            const int c_empties = empties - 1;
            for (int i = 0; i < n; ++i) {
                TTData ctd{};
                if (!tt_probe_fast(list[i].key, ctd, SingleThread)) continue;

                const bool exact_ok = (ctd.is_exact && ctd.mpc_level == 0 && ctd.depth >= c_empties);
                const bool mid_ok   = (!ctd.is_exact && ctd.depth >= c_depth && ctd.mpc_level <= mpc_lvl);
                const bool valid_ok = exact_ok || mid_ok;

                if (valid_ok && ctd.score_hi < SCORE_INF) {
                    const int child_hi_neg = ctd.is_exact
                        ? (-static_cast<int>(ctd.score_hi) * SCORE_UNIT)
                        : -static_cast<int>(ctd.score_hi);
                    if (child_hi_neg >= beta) {
                        const int16_t cb = static_cast<int16_t>(std::clamp(child_hi_neg, -SCORE_MAX, SCORE_MAX));
                        const uint8_t etc_cost = encode_tt_cost(ts.nodes - nodes_before);
                        tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                                      cb, static_cast<int16_t>(SCORE_INF), list[i].sq, gen_, SingleThread, etc_cost);
                        out_imm_score = child_hi_neg;
                        return -1;
                    }
                }

                if (valid_ok && ctd.score_lo > -SCORE_INF) {
                    const int parent_hi = ctd.is_exact
                        ? (-static_cast<int>(ctd.score_lo) * SCORE_UNIT)
                        : -static_cast<int>(ctd.score_lo);
                    if (parent_hi <= alpha) {
                        if (parent_hi > best) {
                            best    = parent_hi;
                            best_sq = list[i].sq;
                        }
                        ++move_index;
                        list[i]      = list[--n];
                        etc_bonus[i] = etc_bonus[n];
                        --i;
                        continue;
                    }
                }

                const bool c_rel = ctd.is_exact || (ctd.depth >= c_depth - 2 && ctd.mpc_level <= mpc_lvl);
                if (ctd.score_hi < SCORE_INF) {
                    const int parent_lo = ctd.is_exact
                        ? (-static_cast<int>(ctd.score_hi) * SCORE_UNIT)
                        : -static_cast<int>(ctd.score_hi);
                    if (parent_lo >= beta && c_rel) {
                        etc_bonus[i] = static_cast<int16_t>(std::clamp(2048 + (parent_lo >> 3), -30000, 30000));
                    } else if (parent_lo >= alpha) {
                        etc_bonus[i] = static_cast<int16_t>(std::clamp(
                            (ctd.depth >= 3 || ctd.is_exact)
                                ? (256 + (parent_lo >> 3))
                                : (128 + (parent_lo >> 4)),
                            -30000, 30000));
                    }
                }
                if (etc_bonus[i] == 0 && ctd.score_lo > -SCORE_INF) {
                    const int parent_hi = ctd.is_exact
                        ? (-static_cast<int>(ctd.score_lo) * SCORE_UNIT)
                        : -static_cast<int>(ctd.score_lo);
                    if (parent_hi <= alpha) {
                        etc_bonus[i] = static_cast<int16_t>(std::clamp(
                            (ctd.depth >= 3 || ctd.is_exact)
                                ? (-512 + std::min(0, parent_hi >> 3))
                                : -256,
                            -30000, 30000));
                    }
                }
            }
        }

        if (n <= 0) {
            out_has_child_mo3 = false;
            return 0;
        }
        if (n == 1) {
            list[0].c_moves = ~0ULL;
            list[0].order_score = 0;
            scratch.ord[0] = 0;
            scratch.sort_key[0] = 0x80000000ULL << 32;
            out_has_child_mo3 = false;
            return 1;
        }

        const uint8_t k0 = ts.killers[ply & 63][0];
        const uint8_t k1 = ts.killers[ply & 63][1];
        const uint8_t cm = (prev_sq < 64) ? ts.countermoves[ply & 1][prev_sq] : MOVE_NONE;
        const bool use_eg_mo = (use_eval_mo && depth >= empties && mo_eval_ != nullptr && mo_eval_->loaded);
        const bool use_eg_mo_v3 = (use_eg_mo && mo_eval_->is_v3());
        const bool use_eg_mo_v2 = (use_eg_mo && !use_eg_mo_v3 && mo_eval_->is_v2());
        const bool use_eg_1ply_mo = use_eg_mo_v3 && (mpc_probe_depth == 0) &&
            (IsPV ? (empties >= 20 && n >= 4)
                  : (empties >= cfg.eg_1ply_min_empties && n >= 5 && alpha > -SCORE_MAX + 512));
        const bool use_mid_mo = (use_eval_mo && !use_eg_mo && depth < empties &&
                                 mid_mo_eval_ != nullptr && mid_mo_eval_->is_valid());
        const bool use_1ply_mo = (use_mid_mo || (detail::has_d2_to_d1_v<Eval> && detail::has_mo_delta_v<Eval>)) &&
                                 !use_eg_mo && (depth < empties) && (n >= 3) &&
                                 (depth >= (IsPV ? 9 : 10));
        const bool has_child_mo3 = (use_eg_mo_v3 || use_mid_mo);
        out_has_child_mo3 = has_child_mo3;
        const bool need_store_child_mo3 = has_child_mo3 && (child_needs_mo3 || use_1ply_mo || use_eg_1ply_mo);
        if (has_child_mo3 && !has_inv_mo3) {
            const auto cur_mo3 = (pre_mo3 != nullptr)
                ? *pre_mo3
                : eval::EndgameMoEval::init_state_v3(P, O);
            inv_mo3 = eval::EndgameMoEval::invert_v3(cur_mo3);
            has_inv_mo3 = true;
        }
        const int sort_alpha = std::max(-SCORE_MAX, alpha - 384);
        const int child_beta_cut = -sort_alpha;
        const int8_t* eg_v3_w = use_eg_mo_v3 ? mo_eval_->stage_weights_v3(empties - 1) : nullptr;
        const int32_t eg_v3_b = use_eg_mo_v3 ? mo_eval_->stage_bias_v3(empties - 1) : 0;
        const int8_t* mid_v3_w = use_mid_mo ? mid_mo_eval_->stage_weights(ply + 1) : nullptr;
        const int32_t mid_v3_b = use_mid_mo ? mid_mo_eval_->stage_bias(ply + 1) : 0;
        const int cmh_q4 = (cfg.cmh_scale > 0.0f && prev_sq < 64)
            ? ((cfg.cmh_scale == 1.0f) ? 16 : static_cast<int>(std::lround(static_cast<double>(cfg.cmh_scale) * 16.0)))
            : 0;
        const bool fast_mo_path = !use_eval_mo || use_eg_mo_v3 || use_mid_mo;

        const int8_t* mo3_w = use_eg_mo_v3 ? eg_v3_w : mid_v3_w;
        const int32_t mo3_b = use_eg_mo_v3 ? eg_v3_b : mid_v3_b;
        for (int i = 0; i < n; ++i) {
            const uint8_t sq = list[i].sq;
            const uint64_t fl = list[i].fl;
            const uint64_t cP = O ^ fl;
            const uint64_t cO = P ^ fl ^ (1ULL << sq);
            const uint64_t c_moves = bb::get_moves(cP, cO);
            list[i].c_moves = c_moves;
            const int kc_bonus = (sq == k0) ? 48 : ((sq == k1) ? 32 : ((sq == cm) ? 24 : 0));
            int mob_pen;
#if P2C_MID_SKIP_POT_MOB
            const int opp_wmob = bb::popcount(c_moves) + bb::popcount_corners(c_moves);
            if (use_eval_mo) {
                mob_pen = use_1ply_mo ? (opp_wmob * 12) : (opp_wmob * 24);
            } else if (depth >= 5) {
                const int opp_wpot = bb::get_weighted_potential_mobility(cP, cO);
                mob_pen = opp_wmob * 24 + opp_wpot * 12;
            } else {
                mob_pen = opp_wmob * 16;
            }
#else
            if (use_1ply_mo) {
                mob_pen = calc_two_wmob_plus_wpot(c_moves, cP, cO) * 6;
            } else if (depth >= 5) {
                mob_pen = calc_two_wmob_plus_wpot(c_moves, cP, cO) * 12;
            } else {
                mob_pen = (bb::popcount(c_moves) + bb::popcount_corners(c_moves)) * 16;
            }
#endif
            const int etc_b = do_etc ? static_cast<int>(etc_bonus[i]) : 0;
            const int base = ts.history[ply & 1][sq] + detail::STATIC_SQ_BONUS[sq]
                           - mob_pen + etc_b + kc_bonus;
            base_arr[i] = static_cast<int16_t>(std::clamp(base, -30000, 30000));
            if (__builtin_expect(!fast_mo_path, 0)) continue;
            const int cmh_val = (cmh_q4 > 0)
                ? ((static_cast<int>(ts.cmh[ply & 1][prev_sq][sq]) * cmh_q4) >> 4) : 0;
            int ord;
            if (use_eval_mo) {
                const auto c_st = eval::EndgameMoEval::step_from_inv_v3(inv_mo3, sq, fl);
                if (need_store_child_mo3) child_mo3[i] = c_st;
                const int child_eval = eval::EndgameMoEval::evaluate_state_v3_with_ptr(c_st, mo3_w, mo3_b);
                ord = -child_eval + (base >> 2) + (cmh_val >> 1);
            } else {
                ord = base + cmh_val;
            }
            if (ts.tid > 0) {
                ord += ((sq * 5 + ts.tid * 11) & 15);
            }
            list[i].order_score = ord;
        }

        if (__builtin_expect(!fast_mo_path, 0)) {
            pvs_prepare_moves_legacy_ord<IsPV>(
                P, O, n, depth, alpha, ply, empties, use_eval_mo, use_eg_mo,
                use_eg_mo_v2, use_1ply_mo, prev_sq, cfg, eval, ts, scratch
            );
        } else if (use_1ply_mo) {
            pvs_mid_1ply_mo_refine<IsPV>(P, O, n, ply, child_beta_cut, cfg, ts,
                                         list, child_mo3, base_arr, idx_arr);
        }

        if (__builtin_expect(use_eg_1ply_mo, 0)) {
            pvs_eg_1ply_mo_refine(P, O, n, alpha, beta, empties, cfg, ts, list, child_mo3, base_arr, idx_arr);
        }

        int best_0 = 0;
        for (int i = 0; i < n; ++i) {
            scratch.ord[i] = static_cast<uint8_t>(i);
            scratch.sort_key[i] = (static_cast<uint64_t>(static_cast<uint32_t>(list[i].order_score) ^ 0x80000000u) << 32) | static_cast<uint64_t>(i);
            if (list[i].order_score > list[best_0].order_score) best_0 = i;
        }
        if (best_0 != 0) {
            std::swap(scratch.ord[0], scratch.ord[best_0]);
            std::swap(scratch.sort_key[0], scratch.sort_key[best_0]);
        }
        if (!do_etc && depth >= 2 && (empties > 16 || depth < empties) && list[best_0].key == 0ULL) {
            const uint64_t bfl = list[best_0].fl;
            const uint64_t bcP = O ^ bfl;
            const uint64_t bcO = P ^ bfl ^ (1ULL << list[best_0].sq);
            const uint64_t bck = hash_board(bcP, bcO);
            list[best_0].key = bck;
            tt_.prefetch(bck);
        }
        return n;
    }

    template <bool SingleThread>
    [[gnu::noinline]]
    int pvs_exact_handoff(uint64_t P, uint64_t O, int alpha, int beta, int empties,
                          uint64_t pre_moves, bool eg_mpc_active,
                          detail::ThreadState& ts) noexcept {
        if (alpha >= SCORE_MAX) return SCORE_MAX;
        if (beta <= -SCORE_MAX) return -SCORE_MAX;
        int a_eg = std::clamp(floor_div128(alpha), -64, 64);
        int b_eg = std::clamp(ceil_div128(beta), -64, 64);
        if (a_eg >= b_eg) b_eg = a_eg + 1;
        const uint8_t parity = compute_parity(P, O);
        struct LocalTTCompactGuard {
            LocalEndgameTT* ltt;
            bool prev;
            LocalTTCompactGuard(LocalEndgameTT* p, bool compact) noexcept
                : ltt(p), prev(p ? p->is_compact() : false) {
                if (ltt) ltt->set_compact_mode(compact);
            }
            ~LocalTTCompactGuard() noexcept {
                if (ltt) ltt->set_compact_mode(prev);
            }
        } compact_guard(ts.local_tt, eg_mpc_active);
        const int eg = detail::solve_endgame_tt_abort<SingleThread>(
            P, O, a_eg, b_eg, parity, empties, tt_, gen_, ts.nodes, ts.abort, ts.tid,
            ts.local_tt, mo_eval_.get(), pre_moves);
        if (std::abs(eg) >= SCORE_ABORT) return SCORE_ABORT;
        return eg * SCORE_UNIT;
    }

    [[gnu::noinline]]
    int pvs_leaf_eval(uint64_t P, uint64_t O, uint64_t moves, int alpha, int beta,
                      int ply, int empties, bool is_pv, uint8_t mpc_lvl,
                      uint8_t prev_sq, uint8_t mpc_probe_depth,
                      const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts) const noexcept {
        if constexpr (detail::has_cascade_fg_v<Eval>) {
            if (__builtin_expect(ts.fg_collector != nullptr, 0) &&
                !is_pv && beta == alpha + 1 && empties > 20 && std::abs(alpha) < SCORE_MAX) {
                int16_t ys1 = 0, yg2 = 0, yfull = 0;
                uint16_t sig = 0;
                eval.evaluate_components(P, O, ply, moves, ys1, yg2, yfull, sig);
                ts.fg_collector->template record_leaf<Eval>(
                    static_cast<uint8_t>(Eval::stage_for_ply(ply)),
                    static_cast<uint8_t>(mpc_probe_depth > 0 ? 1 : 0),
                    static_cast<uint8_t>(empties),
                    alpha, ys1, yg2, yfull, sig
                );
                if (!cfg.fast_gate || mpc_lvl == 0) {
                    return apply_corr(yfull, P, O, ply, empties, prev_sq, cfg, ts);
                }
            }
            if (!is_pv && beta == alpha + 1 && cfg.fast_gate && (mpc_lvl > 0) &&
                std::abs(alpha) < SCORE_MAX && std::abs(beta) < SCORE_MAX) {
                const int fg_mode = (mpc_probe_depth > 0) ? 1 : 0;
                bool lazy_hit = false;
                const eval::EvalOutput eo = eval.evaluate_cascade_lazy(
                    P, O, ply, moves, alpha, beta, fg_mode, lazy_hit, nullptr, empties
                );
                return apply_corr(eo.score, P, O, ply, empties, prev_sq, cfg, ts);
            }
        } else if constexpr (Eval::kHasFastGate) {
            if (!is_pv && cfg.fast_gate &&
                std::abs(alpha) < SCORE_MAX && std::abs(beta) < SCORE_MAX) {
                const float fg_sig = (mpc_ != nullptr) ? mpc_->fast_gate_sigma(ply / 10) : 640.0f;
                const int fg_margin = static_cast<int>(std::ceil(cfg.fast_gate_mult * fg_sig));
                bool lazy_hit = false;
                eval::EvalOutput eo;
                if constexpr (detail::has_reg_diff_v<Eval>) {
                    eo = eval.evaluate_lazy_with_moves(P, O, ply, moves, alpha, beta, fg_margin, lazy_hit);
                } else {
                    eo = eval.evaluate_lazy(P, O, ply, alpha, beta, fg_margin, lazy_hit);
                }
                return apply_corr(eo.score, P, O, ply, empties, prev_sq, cfg, ts);
            }
        }
        eval::EvalOutput eo = eval.evaluate_with_moves(P, O, ply, moves);
        return apply_corr(eo.score, P, O, ply, empties, prev_sq, cfg, ts);
    }

    template <bool SingleThread>
    [[gnu::noinline]]
    bool pvs_try_mpc(uint64_t P, uint64_t O, uint64_t moves, uint64_t key,
                     int depth, int alpha, int beta, int ply, int empties,
                     uint8_t mpc_lvl, uint8_t prev_sq, uint8_t mpc_probe_depth,
                     float mpc_t_override, const eval::EndgameMoEval::MoState3* pre_mo3,
                     bool cut_node, const SearchConfig& cfg, Eval& eval,
                     detail::ThreadState& ts, eval::EvalOutput& static_eo,
                     bool& has_static_eval, uint8_t& tt_m1, uint8_t& tt_m1_depth,
                     int& out_ret) noexcept {
        MpcEntry me{};
        int ds = 0;
        int margin = 0;
        bool mpc_ready = false;
        bool is_eg_mpc = false;
        float cur_eg_t = cfg.endgame_mpc_t;
        float cur_mid_t = cfg.mpc_t_base;
        const float eg_sigma_mult = std::clamp(1.0f + cfg.eg_k_scale, 0.50f, 2.00f);
        uint16_t leaf_sig_used = 0;

        auto init_mpc_t = [&](bool is_eg) noexcept {
            is_eg_mpc = is_eg;
            const uint8_t base_mid_lvl = resolve_midgame_mpc_level(cfg);
            cur_eg_t = cfg.multi_stage_mpc ? MpcTable::selectivity_t(mpc_lvl) : cfg.endgame_mpc_t;
            cur_mid_t = (mpc_lvl < base_mid_lvl)
                ? std::max(cfg.mpc_t_base, MpcTable::selectivity_t(mpc_lvl))
                : cfg.mpc_t_base;
            if (mpc_t_override > 0.0f) {
                cur_eg_t  = std::max(cur_eg_t, mpc_t_override);
                cur_mid_t = std::max(cur_mid_t, mpc_t_override);
            }
            if (!is_eg && depth == 3) {
                cur_mid_t += cfg.mid_mpc_d3_t_offset;
            }
        };

        if (depth >= empties && cfg.endgame_mpc_empties > 0 &&
            empties >= MpcTable::kEgMpcMinEmpties && empties <= MpcTable::kEgMpcMaxEmpties) {
            if (mpc_->get_eg_entry(empties, me)) {
                init_mpc_t(true);
                ds = eg_mpc_shallow_depth(empties);
                mpc_ready = (ds >= 1);
            }
        } else if (depth < empties && depth >= (cfg.mid_mpc_d3 ? 3 : 4) && depth <= MpcTable::kMaxDepth) {
            if (mpc_->get_entry(ply, depth, me)) {
                init_mpc_t(false);
                ds = eg_d2_shallow_depth(depth);
                mpc_ready = (ds >= 1);
            }
        } else if (cfg.static_mpc && mpc_probe_depth == 0 && depth < empties && depth == 2) {
            if (mpc_->get_entry(ply, 2, me)) {
                if (!has_static_eval) {
                    static_eo = eval.evaluate_with_moves(P, O, ply, moves);
                    static_eo.score = static_cast<int16_t>(
                        apply_corr(static_eo.score, P, O, ply, empties, prev_sq, cfg, ts));
                    has_static_eval = true;
                }
                const uint16_t leaf_sig = Eval::kHasSigma ? static_eo.sigma : 0;
                const int s_margin = mpc_->calc_margin(me, cfg.mpc_t_base, ply, empties, leaf_sig, cfg.mpc_dyn_t, cfg.mpc_dyn_t_slope);
                const int pred = MpcTable::predict_score(me, static_eo.score);
                if (beta + s_margin <= SCORE_MAX && pred >= beta + s_margin) {
                    out_ret = beta;
                    return true;
                }
                if (alpha - s_margin >= -SCORE_MAX && pred <= alpha - s_margin) {
                    out_ret = alpha;
                    return true;
                }
            }
        }

        if (!mpc_ready) return false;

        const float s_0_to_ds = mpc_->mid_sigma_units(ply, ds, 0);
        const float gate_k = is_eg_mpc ? cfg.eg_mpc_gate_k : cfg.mid_mpc_gate_k;
        const int gate_pad = static_cast<int>(std::ceil(gate_k * s_0_to_ds));
        bool pass_stage1 = true;
        const bool ua_active = cfg.use_ua_mpc && (cfg.ua_mpc_strength > 0.0f) && mpc_->has_ua(is_eg_mpc);
        float ua_scale_used = 1.0f;
        const bool asym_mid_mpc = cfg.cut_asym_mpc && !is_eg_mpc &&
                                  (mpc_probe_depth == 0) && (cfg.cut_mpc_t_delta > 0.0f);
        const float t_mid_beta  = asym_mid_mpc
            ? (cut_node ? std::max(0.35f, cur_mid_t - cfg.cut_mpc_t_delta) : cur_mid_t)
            : cur_mid_t;
        const float t_mid_alpha = asym_mid_mpc
            ? (cur_mid_t + cfg.cut_mpc_t_delta)
            : cur_mid_t;
        int margin_beta = margin;
        int margin_alpha = margin;
        auto compute_margins = [&](uint16_t sig) noexcept {
            if (is_eg_mpc) {
                margin = mpc_->calc_eg_margin(me, cur_eg_t, ply, sig, eg_sigma_mult);
                margin_beta = margin;
                margin_alpha = margin;
            } else if (!asym_mid_mpc) {
                margin = mpc_->calc_margin(me, cur_mid_t, ply, empties, sig, cfg.mpc_dyn_t, cfg.mpc_dyn_t_slope);
                margin_beta = margin;
                margin_alpha = margin;
            } else {
                margin_beta  = mpc_->calc_margin(me, t_mid_beta,  ply, empties, sig, cfg.mpc_dyn_t, cfg.mpc_dyn_t_slope);
                margin_alpha = mpc_->calc_margin(me, t_mid_alpha, ply, empties, sig, cfg.mpc_dyn_t, cfg.mpc_dyn_t_slope);
                margin = std::min(margin_beta, margin_alpha);
            }
        };
        auto check_stage1_ua = [&](int eval_sc1, int base_margin) noexcept -> bool {
            const int min_m = static_cast<int>(std::floor(static_cast<float>(base_margin) * mpc_->ua_min_scale(is_eg_mpc)));
            bool may_static_cut = false;
            if (cfg.static_mpc && !is_eg_mpc && mpc_probe_depth == 0 && depth >= 8 && depth < empties) {
                const float t0 = std::max(cur_mid_t, cfg.mpc_t_base) + cfg.static_mpc_d8_t_offset;
                const int min_margin0 = static_cast<int>(std::ceil(t0 * std::hypot(me.sigma, s_0_to_ds)));
                const int pred0 = MpcTable::predict_score(me, eval_sc1);
                may_static_cut = (beta + min_margin0 <= SCORE_MAX && pred0 >= beta + min_margin0) ||
                                 (alpha - min_margin0 >= -SCORE_MAX && pred0 <= alpha - min_margin0);
            }
            const bool may_probe = (eval_sc1 >= beta)
                ? ((beta + min_m <= SCORE_MAX) && (eval_sc1 >= beta + min_m - gate_pad))
                : ((alpha - min_m >= -SCORE_MAX) && (eval_sc1 <= alpha - min_m + gate_pad));
            return may_static_cut || may_probe;
        };

        if constexpr (Eval::kHasSigma && detail::has_eval_score_only_v<Eval> && detail::has_eval_sigma_only_v<Eval>) {
            const int16_t sc_only = static_cast<int16_t>(
                apply_corr(eval.evaluate_score_only(ply), P, O, ply, empties, prev_sq, cfg, ts));
            static_eo = eval::EvalOutput{sc_only, 0u};
            has_static_eval = true;
            if (!eval.use_sigma()) {
                leaf_sig_used = 0u;
                compute_margins(0u);
                if (ua_active && !check_stage1_ua(static_cast<int>(sc_only), margin)) {
                    pass_stage1 = false;
                }
            } else {
                const int eval_sc1 = static_cast<int>(sc_only);
                const float t_mid_min = asym_mid_mpc ? std::min(t_mid_beta, t_mid_alpha) : cur_mid_t;
                int min_margin = is_eg_mpc
                    ? mpc_->calc_eg_margin(me, cur_eg_t, ply, 1u, eg_sigma_mult)
                    : mpc_->calc_margin(me, t_mid_min, ply, empties, 1u, cfg.mpc_dyn_t, cfg.mpc_dyn_t_slope);
                if (ua_active) {
                    min_margin = static_cast<int>(std::floor(static_cast<float>(min_margin) * mpc_->ua_min_scale(is_eg_mpc)));
                }
                bool may_static_cut = false;
                if (cfg.static_mpc && !is_eg_mpc && mpc_probe_depth == 0 && depth >= 8 && depth < empties) {
                    const float t0 = std::max(cur_mid_t, cfg.mpc_t_base) + cfg.static_mpc_d8_t_offset;
                    const int min_margin0 = static_cast<int>(std::ceil(t0 * std::hypot(me.sigma, s_0_to_ds)));
                    const int pred0 = MpcTable::predict_score(me, eval_sc1);
                    may_static_cut = (beta + min_margin0 <= SCORE_MAX && pred0 >= beta + min_margin0) ||
                                     (alpha - min_margin0 >= -SCORE_MAX && pred0 <= alpha - min_margin0);
                }
                const bool may_probe = (eval_sc1 >= beta)
                    ? ((beta + min_margin <= SCORE_MAX) && (eval_sc1 >= beta + min_margin - gate_pad))
                    : ((alpha - min_margin >= -SCORE_MAX) && (eval_sc1 <= alpha - min_margin + gate_pad));
                if (!may_static_cut && !may_probe) {
                    pass_stage1 = false;
                } else {
                    leaf_sig_used = eval.evaluate_sigma_only(ply);
                    static_eo.sigma = leaf_sig_used;
                    compute_margins(leaf_sig_used);
                }
            }
        } else {
            if (!has_static_eval) {
                static_eo = eval.evaluate_with_moves(P, O, ply, moves);
                static_eo.score = static_cast<int16_t>(
                    apply_corr(static_eo.score, P, O, ply, empties, prev_sq, cfg, ts));
                has_static_eval = true;
            }
            leaf_sig_used = Eval::kHasSigma ? static_eo.sigma : 0u;
            compute_margins(leaf_sig_used);
            if (ua_active && !check_stage1_ua(static_cast<int>(static_eo.score), margin)) {
                pass_stage1 = false;
            }
        }

        if (!pass_stage1) return false;

        if (cfg.static_mpc && !is_eg_mpc && mpc_probe_depth == 0 && depth >= 8 && depth < empties) {
            const float s_leaf = std::max(
                s_0_to_ds,
                (leaf_sig_used > 0) ? static_cast<float>(leaf_sig_used) : mpc_->mean_leaf_sigma(ply / 10)
            );
            const float sigma_0 = std::hypot(me.sigma, s_leaf);
            const float t0 = std::max(cur_mid_t, cfg.mpc_t_base) + cfg.static_mpc_d8_t_offset;
            const int margin0 = static_cast<int>(std::ceil(t0 * sigma_0));
            const int pred0 = MpcTable::predict_score(me, static_eo.score);
            if (beta + margin0 <= SCORE_MAX && pred0 >= beta + margin0) {
                out_ret = beta;
                return true;
            }
            if (alpha - margin0 >= -SCORE_MAX && pred0 <= alpha - margin0) {
                out_ret = alpha;
                return true;
            }
        }

        if (ua_active) {
            const float ua_min = mpc_->ua_min_scale(is_eg_mpc);
            const int eval_sc_chk = static_cast<int>(static_eo.score);
            const int m_chk = static_cast<int>(std::floor(
                static_cast<float>((eval_sc_chk >= beta) ? margin_beta : margin_alpha) * ua_min));
            const bool can_cut = (eval_sc_chk >= beta)
                ? ((beta + m_chk <= SCORE_MAX) && (eval_sc_chk >= beta + m_chk - gate_pad))
                : ((alpha - m_chk >= -SCORE_MAX) && (eval_sc_chk <= alpha - m_chk + gate_pad));
            if (!can_cut) return false;

            ua_scale_used = mpc_->calc_ua_scale(
                is_eg_mpc, P, O,
                bb::popcount(moves), bb::popcount(bb::get_moves(O, P)),
                empties, static_eo.score, cfg.ua_mpc_strength);
            margin_beta  = static_cast<int>(std::ceil(static_cast<float>(margin_beta)  * ua_scale_used));
            margin_alpha = static_cast<int>(std::ceil(static_cast<float>(margin_alpha) * ua_scale_used));
            margin = std::min(margin_beta, margin_alpha);
        }

        TreeStrapCollector* const saved_ts = ts.ts_collector;
        ts.ts_collector = nullptr;
        const bool allow_rec = (!cfg.mpc_no_recursive && mpc_probe_depth == 0 &&
            (is_eg_mpc ? (ds >= 4) : (cfg.mid_mpc_recursive && ds >= 4 && empties >= depth + 3)));
        float child_t = 0.0f;
        uint8_t probe_mpc_lvl = 0;
        if (allow_rec) {
            child_t = is_eg_mpc
                ? std::min(std::max(cur_eg_t, 2.30f), cur_eg_t + cfg.eg_child_t_offset)
                : std::max(cur_mid_t + 0.55f, 1.65f);
            probe_mpc_lvl = std::min<uint8_t>(mpc_lvl, MpcTable::midgame_mpc_level_for_t(child_t));
            if (probe_mpc_lvl > 0) {
                const float sigma_in = mpc_->mid_sigma_units(ply, ds, eg_d2_shallow_depth(ds));
                const float rec_var_w = is_eg_mpc ? cfg.rec_var_w_eg : 0.25f;
                me.sigma = std::sqrt(me.sigma * me.sigma + rec_var_w * sigma_in * sigma_in);
                compute_margins(leaf_sig_used);
                if (ua_active) {
                    margin_beta  = static_cast<int>(std::ceil(static_cast<float>(margin_beta)  * ua_scale_used));
                    margin_alpha = static_cast<int>(std::ceil(static_cast<float>(margin_alpha) * ua_scale_used));
                    margin = std::min(margin_beta, margin_alpha);
                }
            }
        }
        const uint8_t next_probe_depth = static_cast<uint8_t>(mpc_probe_depth + 1);
        int mpc_ret = 0;
        bool mpc_done = false;
        const int eval_sc = static_cast<int>(static_eo.score);
        bool mpc_probed = false;

        if (eval_sc >= beta) {
            const int bound_b = beta + margin_beta;
            if (bound_b <= SCORE_MAX && eval_sc >= bound_b - gate_pad) {
                const int t_b = (me.a == 1.0f && me.b == 0.0f)
                    ? bound_b
                    : static_cast<int>(std::ceil((static_cast<float>(bound_b) - me.b) * me.inv_a));
                if (t_b <= SCORE_MAX) {
                    mpc_probed = true;
                    const int probe_b = std::clamp(t_b, -SCORE_MAX + 1, SCORE_MAX);
                    int sc;
                    if (!is_eg_mpc && ds < empties && ds <= 3 && cfg.disable_lmr &&
                        cfg.etc_min_depth > 3 && ts.corr_hist == nullptr) {
                        if (ds == 1) {
                            sc = pvs_depth1_nws(P, O, probe_b - 1, ply, empties, probe_mpc_lvl,
                                                cfg, eval, ts, MOVE_NONE, moves, next_probe_depth);
                        } else if (ds == 2) {
                            sc = pvs_depth2_nws_impl<SingleThread>(P, O, probe_b - 1, ply, empties,
                                                                   probe_mpc_lvl, cfg, eval, ts,
                                                                   MOVE_NONE, moves, next_probe_depth, key);
                        } else {
                            sc = pvs_depth3_nws_impl<SingleThread>(P, O, probe_b - 1, ply, empties,
                                                                   probe_mpc_lvl, cfg, eval, ts,
                                                                   MOVE_NONE, moves, next_probe_depth,
                                                                   child_t, key, cut_node);
                        }
                    } else {
                        sc = pvs_impl<SingleThread, false>(
                            P, O, ds, probe_b - 1, probe_b, ply, probe_mpc_lvl, cfg, eval, ts,
                            MOVE_NONE, moves, next_probe_depth, child_t, key, pre_mo3, cut_node);
                    }
                    if (std::abs(sc) >= SCORE_ABORT) {
                        mpc_ret = SCORE_ABORT;
                        mpc_done = true;
                    } else if (sc >= probe_b && MpcTable::predict_score(me, sc) >= bound_b) {
                        mpc_ret = beta;
                        mpc_done = true;
                    }
                }
            }
        } else {
            const int bound_a = alpha - margin_alpha;
            if (bound_a >= -SCORE_MAX && eval_sc <= bound_a + gate_pad) {
                const int t_a = (me.a == 1.0f && me.b == 0.0f)
                    ? bound_a
                    : static_cast<int>(std::floor((static_cast<float>(bound_a) - me.b) * me.inv_a));
                if (t_a >= -SCORE_MAX) {
                    mpc_probed = true;
                    const int probe_a = std::clamp(t_a, -SCORE_MAX, SCORE_MAX - 1);
                    int sc;
                    if (!is_eg_mpc && ds < empties && ds <= 3 && cfg.disable_lmr &&
                        cfg.etc_min_depth > 3 && ts.corr_hist == nullptr) {
                        if (ds == 1) {
                            sc = pvs_depth1_nws(P, O, probe_a, ply, empties, probe_mpc_lvl,
                                                cfg, eval, ts, MOVE_NONE, moves, next_probe_depth);
                        } else if (ds == 2) {
                            sc = pvs_depth2_nws_impl<SingleThread>(P, O, probe_a, ply, empties,
                                                                   probe_mpc_lvl, cfg, eval, ts,
                                                                   MOVE_NONE, moves, next_probe_depth, key);
                        } else {
                            sc = pvs_depth3_nws_impl<SingleThread>(P, O, probe_a, ply, empties,
                                                                   probe_mpc_lvl, cfg, eval, ts,
                                                                   MOVE_NONE, moves, next_probe_depth,
                                                                   child_t, key, cut_node);
                        }
                    } else {
                        sc = pvs_impl<SingleThread, false>(
                            P, O, ds, probe_a, probe_a + 1, ply, probe_mpc_lvl, cfg, eval, ts,
                            MOVE_NONE, moves, next_probe_depth, child_t, key, pre_mo3, cut_node);
                    }
                    if (std::abs(sc) >= SCORE_ABORT) {
                        mpc_ret = SCORE_ABORT;
                        mpc_done = true;
                    } else if (sc <= probe_a && MpcTable::predict_score(me, sc) <= bound_a) {
                        mpc_ret = alpha;
                        mpc_done = true;
                    }
                }
            }
        }

        ts.ts_collector = saved_ts;
        if (mpc_done) {
            if (std::abs(mpc_ret) < SCORE_ABORT && cfg.mpc_tt_store && mpc_probe_depth == 0 && mpc_lvl > 0) {
                const int16_t lo = (mpc_ret >= beta)
                    ? static_cast<int16_t>(std::clamp(beta, -SCORE_MAX, SCORE_MAX))
                    : static_cast<int16_t>(-SCORE_INF);
                const int16_t hi = (mpc_ret >= beta)
                    ? static_cast<int16_t>(SCORE_INF)
                    : static_cast<int16_t>(std::clamp(alpha, -SCORE_MAX, SCORE_MAX));
                tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                              lo, hi, MOVE_NONE, gen_, SingleThread, 0);
            }
            out_ret = mpc_ret;
            return true;
        }
        if (mpc_probed && (tt_m1 == MOVE_NONE || tt_m1_depth < static_cast<uint8_t>(ds))) {
            TTData ptd{};
            if (tt_probe_fast(key, ptd, SingleThread) && ptd.best_move < 64 && ((moves >> ptd.best_move) & 1ULL)) {
                tt_m1 = ptd.best_move;
                tt_m1_depth = ptd.is_exact ? 63u : ptd.depth;
            }
        }
        return false;
    }

    template <bool SingleThread>
    [[gnu::noinline]]
    bool pvs_mid_multicut(uint64_t P, uint64_t O, uint64_t all_moves, int depth, int beta,
                          int ply, uint8_t mpc_lvl, uint8_t prev_sq, float mpc_t_override,
                          uint8_t tt_m1, uint8_t tt_m2, const SearchConfig& cfg,
                          Eval& eval, detail::ThreadState& ts, int& out_ret) noexcept {
        const int mc_c = std::clamp(cfg.multicut_c, 2, 6);
        const int mc_m = std::max(mc_c, std::clamp(cfg.multicut_m, 2, 12));
        if (bb::popcount(all_moves) < mc_c) return false;
        constexpr int kMcR = 2;
        const int d_mc = depth - 1 - kMcR;
        struct McMove {
            uint64_t fl;
            uint64_t c_moves;
            int      ord;
            uint8_t  sq;
        };
        McMove mc_list[MAX_MOVES];
        int mc_n = 0;
        const bb::FlipContextHybrid fctx(P, O);
        const uint8_t k0 = ts.killers[ply & 63][0];
        const uint8_t k1 = ts.killers[ply & 63][1];
        const uint8_t cm = (prev_sq < 64) ? ts.countermoves[ply & 1][prev_sq] : MOVE_NONE;
        const int cmh_q4 = (cfg.cmh_scale > 0.0f && prev_sq < 64)
            ? static_cast<int>(std::lround(static_cast<double>(cfg.cmh_scale) * 16.0)) : 0;
        uint64_t m = all_moves;
        while (m) {
            const int sq = bb::ctz(m);
            m &= (m - 1ULL);
            const uint64_t fl = fctx.calc_flip_unchecked(sq);
            const uint64_t cP = O ^ fl;
            if (cP == 0ULL) {
                out_ret = SCORE_MAX;
                return true;
            }
            const uint64_t cO = P ^ fl ^ (1ULL << sq);
            const uint64_t c_moves = bb::get_moves(cP, cO);
            int ord;
            if (sq == tt_m1) {
                ord = (1 << 30);
            } else if (sq == tt_m2) {
                ord = (1 << 29);
            } else {
                const int opp_wmob = bb::popcount(c_moves) + bb::popcount_corners(c_moves);
                const int kc_bonus = (sq == k0) ? 48 : ((sq == k1) ? 32 : ((sq == cm) ? 24 : 0));
                const int cmh_val = (cmh_q4 > 0)
                    ? ((static_cast<int>(ts.cmh[ply & 1][prev_sq][sq]) * cmh_q4) >> 4) : 0;
                ord = ts.history[ply & 1][sq] + detail::STATIC_SQ_BONUS[sq]
                    - opp_wmob * 16 + kc_bonus + cmh_val;
            }
            mc_list[mc_n++] = McMove{fl, c_moves, ord, static_cast<uint8_t>(sq)};
        }
        const int mc_limit = std::min(mc_n, mc_m);
        int cut_cnt = 0;
        for (int i = 0; i < mc_limit; ++i) {
            if (cut_cnt + (mc_limit - i) < mc_c) break;
            int best_j = i;
            for (int j = i + 1; j < mc_n; ++j) {
                if (mc_list[j].ord > mc_list[best_j].ord) best_j = j;
            }
            if (best_j != i) std::swap(mc_list[i], mc_list[best_j]);
            const auto& mv = mc_list[i];
            const uint64_t cP = O ^ mv.fl;
            const uint64_t cO = P ^ mv.fl ^ (1ULL << mv.sq);
            if constexpr (Eval::kIncremental) {
                eval.make_move(P, O, mv.sq, mv.fl);
            }
            const int sc_raw = pvs_impl<SingleThread, false>(
                cP, cO, d_mc, -beta, -beta + 1, ply + 1, mpc_lvl,
                cfg, eval, ts, mv.sq, mv.c_moves, /*mpc_probe_depth=*/1,
                mpc_t_override, 0ULL, nullptr, false);
            if constexpr (Eval::kIncremental) {
                eval.unmake_move(P, O, mv.sq, mv.fl);
            }
            if (std::abs(sc_raw) >= SCORE_ABORT) {
                out_ret = SCORE_ABORT;
                return true;
            }
            if (-sc_raw >= beta) {
                if (++cut_cnt >= mc_c) {
                    out_ret = beta;
                    return true;
                }
            }
        }
        return false;
    }

    template <bool SingleThread>
    [[gnu::noinline]]
    int pvs_d4_to_d3(uint64_t P, uint64_t O, int sq, uint64_t fl,
                     uint64_t c_moves, uint64_t child_key, int alpha, int ply, int empties,
                     uint8_t mpc_lvl, uint8_t mpc_probe_depth, float mpc_t_override,
                     bool cut_node, const SearchConfig& cfg, Eval& eval,
                     detail::ThreadState& ts) noexcept {
        const uint8_t sq8 = static_cast<uint8_t>(sq);
        const uint64_t cP = O ^ fl;
        const uint64_t cO = P ^ fl ^ (1ULL << sq);
        const int child_alpha = -alpha - 1;
        const int child_beta  = -alpha;
        const int child_empties = empties - 1;
        bool child_tt_hit = false;
        int child_tt_sc = 0;
        uint8_t c_tt_m1 = MOVE_NONE, c_tt_m2 = MOVE_NONE, c_tt_m1_depth = 0;
        const bool probe_d3 = (c_moves != 0ULL);
        if (probe_d3) {
            TTData ctd{};
            if (tt_probe_fast(child_key, ctd, SingleThread)) {
                c_tt_m1 = ctd.best_move;
                c_tt_m2 = ctd.second_move;
                if (c_tt_m1 < 64) {
                    c_tt_m1_depth = ctd.is_exact ? 63u : ctd.depth;
                }
                if (ctd.is_exact && ctd.mpc_level == 0 && ctd.depth >= child_empties) {
                    const int lo = (ctd.score_lo <= -SCORE_INF) ? -SCORE_INF : static_cast<int>(ctd.score_lo) * SCORE_UNIT;
                    const int hi = (ctd.score_hi >=  SCORE_INF) ?  SCORE_INF : static_cast<int>(ctd.score_hi) * SCORE_UNIT;
                    if (lo >= child_beta)       { child_tt_hit = true; child_tt_sc = lo; }
                    else if (hi <= child_alpha) { child_tt_hit = true; child_tt_sc = hi; }
                    else if (lo == hi)          { child_tt_hit = true; child_tt_sc = lo; }
                } else if (!ctd.is_exact && ctd.depth >= 3 && ctd.mpc_level <= mpc_lvl) {
                    if (ctd.score_lo >= child_beta)                                    { child_tt_hit = true; child_tt_sc = ctd.score_lo; }
                    else if (ctd.score_hi <= child_alpha)                              { child_tt_hit = true; child_tt_sc = ctd.score_hi; }
                    else if (ctd.mpc_level == mpc_lvl && ctd.score_lo == ctd.score_hi) { child_tt_hit = true; child_tt_sc = ctd.score_lo; }
                }
            }
        }
        if (child_tt_hit) {
            ++ts.nodes;
            if (check_abort_fast(ts.abort, ts.nodes)) {
                return SCORE_ABORT;
            }
            return -child_tt_sc;
        }
        if constexpr (Eval::kIncremental) {
            eval.make_move(P, O, sq, fl);
        }
        const int sc = pvs_depth3_nws_impl<SingleThread>(
            cP, cO, child_alpha, ply + 1, child_empties, mpc_lvl, cfg, eval, ts,
            sq8, c_moves, mpc_probe_depth, mpc_t_override, child_key, !cut_node,
            probe_d3, c_tt_m1, c_tt_m2, c_tt_m1_depth);
        if constexpr (Eval::kIncremental) {
            eval.unmake_move(P, O, sq, fl);
        }
        if (std::abs(sc) >= SCORE_ABORT) {
            return SCORE_ABORT;
        }
        return -sc;
    }

    template <bool SingleThread>
    [[gnu::noinline]]
    int pvs_d3_to_d2_rare(uint64_t P, uint64_t O, int sq, uint64_t fl,
                          uint64_t c_moves, uint64_t child_key, int alpha, int ply, int empties,
                          uint8_t mpc_lvl, uint8_t mpc_probe_depth, const SearchConfig& cfg,
                          Eval& eval, detail::ThreadState& ts) noexcept {
        const uint8_t sq8 = static_cast<uint8_t>(sq);
        const uint64_t cP = O ^ fl;
        const uint64_t cO = P ^ fl ^ (1ULL << sq);
        const int child_alpha = -alpha - 1;
        const int child_beta  = -alpha;
        const int child_empties = empties - 1;
        bool child_tt_hit = false;
        int child_tt_sc = 0;
        uint8_t c_tt_m1 = MOVE_NONE, c_tt_m2 = MOVE_NONE;
        const bool pre_d2_probe = (cfg.d2_tt_probe && c_moves != 0ULL);
        if (pre_d2_probe) {
            TTData ctd{};
            if (tt_probe_fast(child_key, ctd, SingleThread)) {
                c_tt_m1 = ctd.best_move;
                c_tt_m2 = ctd.second_move;
                if (ctd.is_exact && ctd.mpc_level == 0 && ctd.depth >= child_empties) {
                    const int lo = (ctd.score_lo <= -SCORE_INF) ? -SCORE_INF : static_cast<int>(ctd.score_lo) * SCORE_UNIT;
                    const int hi = (ctd.score_hi >=  SCORE_INF) ?  SCORE_INF : static_cast<int>(ctd.score_hi) * SCORE_UNIT;
                    if (lo >= child_beta)       { child_tt_hit = true; child_tt_sc = lo; }
                    else if (hi <= child_alpha) { child_tt_hit = true; child_tt_sc = hi; }
                    else if (lo == hi)          { child_tt_hit = true; child_tt_sc = lo; }
                } else if (!ctd.is_exact && ctd.depth >= 2 && ctd.mpc_level <= mpc_lvl) {
                    if (ctd.score_lo >= child_beta)                                    { child_tt_hit = true; child_tt_sc = ctd.score_lo; }
                    else if (ctd.score_hi <= child_alpha)                              { child_tt_hit = true; child_tt_sc = ctd.score_hi; }
                    else if (ctd.mpc_level == mpc_lvl && ctd.score_lo == ctd.score_hi) { child_tt_hit = true; child_tt_sc = ctd.score_lo; }
                }
            }
        }
        if (child_tt_hit) {
            ++ts.nodes;
            if (check_abort_fast(ts.abort, ts.nodes)) {
                return SCORE_ABORT;
            }
            return -child_tt_sc;
        }
        if constexpr (Eval::kIncremental) {
            eval.make_move(P, O, sq, fl);
        }
        const int sc = pvs_depth2_nws_impl<SingleThread>(
            cP, cO, child_alpha, ply + 1, child_empties, mpc_lvl, cfg, eval, ts,
            sq8, c_moves, mpc_probe_depth, child_key, pre_d2_probe, c_tt_m1, c_tt_m2);
        if constexpr (Eval::kIncremental) {
            eval.unmake_move(P, O, sq, fl);
        }
        if (std::abs(sc) >= SCORE_ABORT) {
            return SCORE_ABORT;
        }
        return -sc;
    }

    template <bool SingleThread>
    [[gnu::noinline]]
    bool pvs_pv_iid(uint64_t P, uint64_t O, int depth, int alpha, int beta, int ply,
                    uint8_t mpc_lvl, uint8_t prev_sq, uint64_t moves,
                    uint8_t mpc_probe_depth, float mpc_t_override, uint64_t key,
                    const eval::EndgameMoEval::MoState3* pre_mo3,
                    const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                    uint8_t& tt_m1, uint8_t& tt_m2) noexcept {
        const int d_iid = std::max(4, depth - 4);
        const int iid_sc = pvs_impl<SingleThread, true>(
            P, O, d_iid, alpha, beta, ply, mpc_lvl, cfg, eval, ts,
            prev_sq, moves, mpc_probe_depth, mpc_t_override, key, pre_mo3, false);
        if (std::abs(iid_sc) >= SCORE_ABORT) return false;
        TTData itd{};
        if (pv_tt_probe_fast(key, itd, SingleThread) && itd.best_move < 64 && ((moves >> itd.best_move) & 1ULL)) {
            tt_m1 = itd.best_move;
            if (itd.second_move < 64 && itd.second_move != tt_m1 && ((moves >> itd.second_move) & 1ULL)) {
                tt_m2 = itd.second_move;
            }
        } else if (tt_probe_fast(key, itd, SingleThread) && itd.best_move < 64 && ((moves >> itd.best_move) & 1ULL)) {
            tt_m1 = itd.best_move;
            if (itd.second_move < 64 && itd.second_move != tt_m1 && ((moves >> itd.second_move) & 1ULL)) {
                tt_m2 = itd.second_move;
            }
        }
        return true;
    }

    [[gnu::noinline]]
    void pvs_update_corr_and_ts(uint64_t P, uint64_t O, uint64_t key, uint64_t all_moves,
                                int depth, int best, int a0, int b0, int ply, int empties,
                                uint8_t prev_sq, uint8_t mpc_probe_depth,
                                bool has_static_eval, eval::EvalOutput static_eo,
                                const SearchConfig& cfg, const Eval& eval,
                                detail::ThreadState& ts) const noexcept {
        if (ts.corr_hist != nullptr && mpc_probe_depth == 0 && depth >= 3 &&
            std::abs(best) < SCORE_MAX - 128) {
            const int corr_static = has_static_eval
                ? static_cast<int>(static_eo.score)
                : apply_corr(eval_static_score_only(eval, P, O, ply, all_moves),
                             P, O, ply, empties, prev_sq, cfg, ts);
            const bool bound_ok = (best > a0 && best < b0) ||
                                  (best >= b0 && best > corr_static) ||
                                  (best <= a0 && best < corr_static);
            if (bound_ok) {
                ts.corr_hist->update(P, O, ply, empties, prev_sq, depth, best - corr_static);
            }
        }
        if (ts.ts_collector != nullptr && depth >= ts.ts_collector->min_depth &&
            std::abs(best) < SCORE_MAX) {
            ts.ts_collector->record(key, P, O, best, a0, b0, ply, depth);
        }
    }

    template <bool SingleThread, bool IsPV>
    [[gnu::noinline]]
    int pvs_pass_node(uint64_t P, uint64_t O, int depth, int alpha, int beta,
                      int ply, uint8_t mpc_lvl, const SearchConfig& cfg, Eval& eval,
                      detail::ThreadState& ts, uint8_t mpc_probe_depth, float mpc_t_override,
                      const eval::EndgameMoEval::MoState3* pre_mo3, bool cut_node) noexcept {
        const uint64_t opp_moves = bb::get_moves(O, P);
        if (opp_moves == 0ULL) {
            return final_disc_diff(P, O) * SCORE_UNIT;
        }
        if constexpr (Eval::kIncremental) {
            eval.make_pass();
        }
        eval::EndgameMoEval::MoState3 pass_mo3{};
        const eval::EndgameMoEval::MoState3* pass_mo3_ptr = nullptr;
        if (pre_mo3 != nullptr) {
            pass_mo3 = eval::EndgameMoEval::invert_v3(*pre_mo3);
            pass_mo3_ptr = &pass_mo3;
        }
        const int sc = pvs_impl<SingleThread, IsPV>(
            O, P, depth, -beta, -alpha, ply, mpc_lvl, cfg, eval, ts,
            MOVE_NONE, opp_moves, mpc_probe_depth, mpc_t_override, 0ULL, pass_mo3_ptr,
            IsPV ? false : !cut_node);
        if constexpr (Eval::kIncremental) {
            eval.unmake_pass();
        }
        if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
        return -sc;
    }

    template <bool SingleThread>
    [[gnu::noinline]]
    int pvs_lmr_nws_child(uint64_t P, uint64_t O, uint64_t all_moves, uint64_t cP, uint64_t cO,
                          int depth, int alpha, int ply, int empties, int move_index,
                          uint8_t mpc_lvl, uint8_t prev_sq, uint8_t sq8, uint64_t c_moves,
                          uint8_t mpc_probe_depth, float mpc_t_override, uint64_t child_key,
                          const eval::EndgameMoEval::MoState3* child_mo3_ptr, bool cut_node,
                          const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                          eval::EvalOutput& static_eo, bool& has_static_eval) noexcept {
        int red = 0;
        if (mpc_lvl > 0 && mpc_probe_depth == 0 && depth < empties && move_index >= 3 && depth >= 3) {
            if (!has_static_eval) {
                static_eo = eval.evaluate_with_moves(P, O, ply, all_moves);
                static_eo.score = static_cast<int16_t>(
                    apply_corr(static_eo.score, P, O, ply, empties, prev_sq, cfg, ts));
                has_static_eval = true;
            }
            const int gap = alpha - static_cast<int>(static_eo.score);
            if (cfg.midgame_lmr_v2) {
                if (move_index >= 10 && depth >= 7 && gap > 1024) red = 3;
                else if (move_index >= 6 && depth >= 5 && gap > 768) red = 2;
                else if (gap > 512) red = 1;
            } else if (gap > 512) {
                red = 1;
            }
        }
        const int red_depth = (red > 0) ? std::max(1, depth - 1 - red) : (depth - 1);
        int sc = pvs_impl<SingleThread, false>(
            cP, cO, red_depth, -alpha - 1, -alpha, ply + 1, mpc_lvl, cfg, eval, ts,
            sq8, c_moves, mpc_probe_depth, mpc_t_override, child_key, child_mo3_ptr, !cut_node);
        if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
        sc = -sc;
        if (__builtin_expect(red > 0 && sc > alpha, 0)) {
            sc = pvs_impl<SingleThread, false>(
                cP, cO, depth - 1, -alpha - 1, -alpha, ply + 1, mpc_lvl, cfg, eval, ts,
                sq8, c_moves, mpc_probe_depth, mpc_t_override, child_key, child_mo3_ptr, !cut_node);
            if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
            sc = -sc;
        }
        return sc;
    }

    template <bool SingleThread, bool IsPV>
    int pvs_impl(uint64_t P, uint64_t O, int depth, int alpha, int beta,
                 int ply, uint8_t mpc_lvl,
                 const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                 uint8_t prev_sq = MOVE_NONE, uint64_t pre_moves = ~0ULL,
                 uint8_t mpc_probe_depth = 0, float mpc_t_override = 0.0f,
                 uint64_t pre_key = 0ULL,
                 const eval::EndgameMoEval::MoState3* pre_mo3 = nullptr,
                 bool cut_node = false) noexcept {
        const uint64_t nodes_before = ts.nodes;
        ++ts.nodes;
        if (check_abort_fast(ts.abort, ts.nodes)) return SCORE_ABORT;

        const int empties = 64 - bb::popcount(P | O);
        if (__builtin_expect(empties == 0, 0)) {
            return final_disc_diff(P, O) * SCORE_UNIT;
        }
        if (__builtin_expect(empties == 1 && depth >= 1 && ts.ts_collector == nullptr, 0)) {
            return detail::solve_1_exact(P, bb::ctz(~(P | O)), ts.nodes) * SCORE_UNIT;
        }
        if (__builtin_expect(empties == 2 && depth >= 2 && ts.ts_collector == nullptr, 0)) {
            const uint64_t emp = ~(P | O);
            const int s0 = bb::ctz(emp);
            const int s1 = bb::ctz(emp & (emp - 1ULL));
            const int a_eg = std::clamp(floor_div128(alpha), -64, 64);
            const int b_eg = std::clamp(ceil_div128(beta), -64, 64);
            if constexpr (!IsPV) {
                if (beta == alpha + 1) {
                    return -detail::last2_nws(P, O, -b_eg, s0, s1, ts.nodes) * SCORE_UNIT;
                }
            }
            return -detail::last2_min(P, O, -b_eg, -a_eg, s0, s1, false, ts.nodes) * SCORE_UNIT;
        }

        const bool eg_mpc_active = (mpc_lvl > 0 && cfg.mpc_enabled && mpc_ != nullptr &&
                                    cfg.endgame_mpc_empties > 0 && mpc_->has_eg_entries());
        const int eg_handoff = eg_mpc_active
            ? ((cfg.endgame_exact_empties > 0)
                   ? std::min(cfg.endgame_exact_empties, cfg.endgame_mpc_leaf_exact)
                   : cfg.endgame_mpc_leaf_exact)
            : cfg.endgame_exact_empties;

        // Exact endgame handoff with safe floor_div128 / ceil_div128 window conversion
        if (__builtin_expect(empties <= eg_handoff && depth >= empties, 0)) {
            return pvs_exact_handoff<SingleThread>(P, O, alpha, beta, empties, pre_moves, eg_mpc_active, ts);
        }

        // Sound O(1) stability cutoff during full-to-endgame search
        if (__builtin_expect(depth >= empties && empties <= MpcTable::kEgMpcMaxEmpties &&
                             std::abs(alpha) <= SCORE_MAX && std::abs(beta) <= SCORE_MAX, 0)) {
            const int a_eg = std::clamp(floor_div128(alpha), -64, 64);
            const int b_eg = std::clamp(ceil_div128(beta), -64, 64);
            int stab_sc = 0;
            if (stability_cutoff(P, O, a_eg, b_eg, empties, stab_sc)) {
                return stab_sc * SCORE_UNIT;
            }
        }

        if constexpr (!IsPV) {
            if (beta == alpha + 1 && depth < empties && ts.ts_collector == nullptr) {
                if (depth == 1) {
                    --ts.nodes;
                    return pvs_depth1_nws(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                          prev_sq, pre_moves, mpc_probe_depth);
                }
                if (depth == 2) {
                    --ts.nodes;
                    return pvs_depth2_nws_impl<SingleThread>(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                                             prev_sq, pre_moves, mpc_probe_depth, pre_key);
                }
                if (depth == 3 && cfg.disable_lmr && cfg.etc_min_depth > 3 && ts.corr_hist == nullptr) {
                    --ts.nodes;
                    return pvs_depth3_nws_impl<SingleThread>(P, O, alpha, ply, empties, mpc_lvl, cfg, eval, ts,
                                                             prev_sq, pre_moves, mpc_probe_depth, mpc_t_override, pre_key, cut_node);
                }
            }
        }

        if (__builtin_expect(depth <= 0, 0)) {
            const uint64_t moves = (pre_moves != ~0ULL) ? pre_moves : bb::get_moves(P, O);
            if (moves == 0ULL) {
                return pvs_pass_node<SingleThread, IsPV>(
                    P, O, depth, alpha, beta, ply, mpc_lvl, cfg, eval, ts,
                    mpc_probe_depth, mpc_t_override, pre_mo3, cut_node);
            }
            return pvs_leaf_eval(P, O, moves, alpha, beta, ply, empties, IsPV, mpc_lvl,
                                 prev_sq, mpc_probe_depth, cfg, eval, ts);
        }

        const uint64_t key = (pre_key != 0ULL) ? pre_key : hash_board(P, O);
        TTData td{};
        uint8_t tt_m1 = MOVE_NONE;
        uint8_t tt_m2 = MOVE_NONE;
        uint8_t tt_m1_depth = 0;

        if (pre_moves != 0ULL) {
            if constexpr (IsPV) {
                if (depth >= 2) {
                    TTData pv_td{};
                    if (pv_tt_probe_fast(key, pv_td, SingleThread)) {
                        tt_m1 = pv_td.best_move;
                        tt_m2 = pv_td.second_move;
                        if (tt_m1 < 64) {
                            tt_m1_depth = pv_td.is_exact ? 63u : pv_td.depth;
                        }
                    }
                }
            }

            if (tt_probe_fast(key, td, SingleThread)) {
                if (tt_m1 == MOVE_NONE) {
                    tt_m1 = td.best_move;
                    tt_m2 = td.second_move;
                    if (tt_m1 < 64) {
                        tt_m1_depth = td.is_exact ? 63u : td.depth;
                    }
                } else if (tt_m2 == MOVE_NONE) {
                    if (td.best_move < 64 && td.best_move != tt_m1) {
                        tt_m2 = td.best_move;
                    } else if (td.second_move < 64 && td.second_move != tt_m1) {
                        tt_m2 = td.second_move;
                    }
                }
                if constexpr (!IsPV) {
                    if (td.is_exact && td.mpc_level == 0 && td.depth >= empties) {
                        int lo = (td.score_lo <= -SCORE_INF) ? -SCORE_INF : static_cast<int>(td.score_lo) * SCORE_UNIT;
                        int hi = (td.score_hi >=  SCORE_INF) ?  SCORE_INF : static_cast<int>(td.score_hi) * SCORE_UNIT;
                        if (lo >= beta) return lo;
                        if (hi <= alpha) return hi;
                        if (lo == hi) return lo;
                        if (lo > alpha) alpha = lo;
                        if (hi < beta) beta = hi;
                        if (alpha >= beta) return lo;
                    } else if (!td.is_exact && td.depth >= depth && td.mpc_level <= mpc_lvl) {
                        if (td.score_lo >= beta) return td.score_lo;
                        if (td.score_hi <= alpha) return td.score_hi;
                        if (td.mpc_level == mpc_lvl) {
                            if (td.score_lo == td.score_hi) return td.score_lo;
                            if (td.score_lo > alpha) alpha = td.score_lo;
                            if (td.score_hi < beta) beta = td.score_hi;
                            if (alpha >= beta) return td.score_lo;
                        }
                    }
                }
            }
        }

        uint64_t moves = (pre_moves != ~0ULL) ? pre_moves : bb::get_moves(P, O);
        if (__builtin_expect(moves == 0ULL, 0)) {
            return pvs_pass_node<SingleThread, IsPV>(
                P, O, depth, alpha, beta, ply, mpc_lvl, cfg, eval, ts,
                mpc_probe_depth, mpc_t_override, pre_mo3, cut_node);
        }
        const uint64_t all_moves = moves;

        // E37-C: Midgame Internal Iterative Reductions (IIR) on PV/Cut-node without valid TT move
        bool iir_applied = false;
        const bool has_valid_tt_m1 = (tt_m1 < 64 && ((all_moves >> tt_m1) & 1ULL) != 0ULL);
        if (cfg.mid_iir && !has_valid_tt_m1 && (IsPV || cut_node) &&
            depth >= cfg.iir_min_depth && depth < empties && empties >= 24 &&
            mpc_probe_depth == 0 && ts.ts_collector == nullptr) {
            depth -= 1;
            iir_applied = true;
        }

        // Precompute & prefetch tt_m1 child key before MPC/IID so DRAM TT latency overlaps static eval
        uint8_t  pre_tt_m1_sq  = MOVE_NONE;
        uint64_t pre_tt_m1_fl  = 0ULL;
        uint64_t pre_tt_m1_cP  = 0ULL;
        uint64_t pre_tt_m1_cO  = 0ULL;
        uint64_t pre_tt_m1_key = 0ULL;
        if (has_valid_tt_m1 && depth >= 2 && (empties - 1 > eg_handoff || depth - 1 < empties - 1)) {
            pre_tt_m1_sq  = tt_m1;
            pre_tt_m1_fl  = bb::calc_flip_unchecked(P, O, tt_m1);
            pre_tt_m1_cP  = O ^ pre_tt_m1_fl;
            pre_tt_m1_cO  = P ^ pre_tt_m1_fl ^ (1ULL << tt_m1);
            pre_tt_m1_key = hash_board(pre_tt_m1_cP, pre_tt_m1_cO);
            tt_.prefetch(pre_tt_m1_key);
        }

        eval::EvalOutput static_eo{0, 0};
        bool has_static_eval = false;

        if constexpr (!IsPV) {
            if (mpc_lvl > 0 && cfg.mpc_enabled && mpc_ != nullptr &&
                std::abs(alpha) < SCORE_MAX && std::abs(beta) < SCORE_MAX) {
                int mpc_ret = 0;
                if (pvs_try_mpc<SingleThread>(P, O, moves, key, depth, alpha, beta, ply, empties,
                                              mpc_lvl, prev_sq, mpc_probe_depth, mpc_t_override,
                                              pre_mo3, cut_node, cfg, eval, ts, static_eo,
                                              has_static_eval, tt_m1, tt_m1_depth, mpc_ret)) {
                    return mpc_ret;
                }
            }

            if (__builtin_expect(cfg.mid_multicut, 0) && cut_node && beta == alpha + 1 &&
                mpc_probe_depth == 0 && depth >= 6 && depth < empties && empties >= 24 &&
                std::abs(beta) < SCORE_MAX - 128 && ts.ts_collector == nullptr &&
                (!has_static_eval || static_cast<int>(static_eo.score) >= beta - 384)) {
                int mc_ret = 0;
                if (pvs_mid_multicut<SingleThread>(P, O, all_moves, depth, beta, ply, mpc_lvl,
                                                   prev_sq, mpc_t_override, tt_m1, tt_m2,
                                                   cfg, eval, ts, mc_ret)) {
                    return mc_ret;
                }
            }
        }

        const int a0 = alpha;
        const int b0 = beta;
        int best = -SCORE_INF;
        uint8_t best_sq = MOVE_NONE;
        int move_index = 0;

        const bool eg_mo3_avail  = (mo_eval_ != nullptr && mo_eval_->loaded && mo_eval_->is_v3());
        const bool mid_mo3_avail = (mid_mo_eval_ != nullptr && mid_mo_eval_->is_valid());
        const bool need_mo3_here = (depth >= empties) ? eg_mo3_avail : mid_mo3_avail;
        const bool child_terminal_1_2 = (empties - 1 <= 2 && depth - 1 >= empties - 1 && ts.ts_collector == nullptr);
        const bool child_needs_mo3 = !child_terminal_1_2 && need_mo3_here && (depth >= 5);
        eval::EndgameMoEval::MoState3 inv_mo3{};
        bool has_inv_mo3 = false;

        uint64_t failed_mask = 0ULL;
        int num_failed = 0;

        // E13-B: PV-only lightweight IID (parity-preserving d_iid = max(4, depth - 4))
        if constexpr (IsPV) {
            if (!iir_applied && depth >= 8 && depth < empties && tt_m1 == MOVE_NONE && ts.ts_collector == nullptr) {
                if (!pvs_pv_iid<SingleThread>(P, O, depth, alpha, beta, ply, mpc_lvl, prev_sq, moves,
                                              mpc_probe_depth, mpc_t_override, key, pre_mo3, cfg, eval, ts,
                                              tt_m1, tt_m2)) {
                    return SCORE_ABORT;
                }
            }
        }

        const bool do_etc = (!IsPV && depth >= cfg.etc_min_depth && empties > eg_handoff
#if P2C_MID_ETC_NO_PROBE
                             && mpc_probe_depth == 0
#endif
                            );

        // Unified zero-closure child-move loop:
        //   phase 0: tt_m1, phase 1: tt_m2, phase 2: single-move or pvs_prepare_moves, phase 3: prepared list
        int phase = 0;
        int prep_n = 0;
        int prep_i = 0;
        bool has_child_mo3 = false;
        detail::ThreadState::PlyScratch* scratch_ptr = nullptr;
        struct ScratchDepthGuard {
            int& sd;
            bool pushed = false;
            explicit ScratchDepthGuard(int& s) noexcept : sd(s) {}
            ~ScratchDepthGuard() noexcept { if (pushed) --sd; }
        } sd_guard(ts.scratch_depth);

        const bool skip_eval_update = child_terminal_1_2 ||
                                      (depth >= empties && cfg.endgame_mpc_empties == 0 &&
                                       ts.corr_hist == nullptr &&
                                       mo_eval_ != nullptr && mo_eval_->loaded);
        for (;;) {
            int sq;
            uint64_t fl, cP, cO;
            uint64_t c_moves = ~0ULL;
            bool already_prefetched = false;
            uint64_t child_key = 0ULL;
            eval::EndgameMoEval::MoState3 child_mo3_local{};
            const eval::EndgameMoEval::MoState3* child_mo3_ptr = nullptr;

            if (phase < 2) {
                const uint8_t msq = (phase == 0) ? tt_m1 : tt_m2;
                const bool use_pre = (phase == 0 && msq == pre_tt_m1_sq && msq < 64);
                ++phase;
                if (msq >= 64 || ((moves >> msq) & 1ULL) == 0ULL) continue;
                moves &= ~(1ULL << msq);
                sq = msq;
                if (use_pre) {
                    fl = pre_tt_m1_fl;
                    cP = pre_tt_m1_cP;
                    cO = pre_tt_m1_cO;
                    child_key = pre_tt_m1_key;
                    already_prefetched = true;
                } else {
                    fl = bb::calc_flip_unchecked(P, O, sq);
                    cP = O ^ fl;
                    cO = P ^ fl ^ (1ULL << sq);
                }
            } else if (phase == 2) {
                ++phase;
                if (moves == 0ULL) break;
                if ((moves & (moves - 1ULL)) == 0ULL) {
                    sq = bb::ctz(moves);
                    moves = 0ULL;
                    fl = bb::calc_flip_unchecked(P, O, sq);
                    cP = O ^ fl;
                    if (cP == 0ULL) {
                        tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                                      static_cast<int16_t>(SCORE_MAX), static_cast<int16_t>(SCORE_INF),
                                      static_cast<uint8_t>(sq), gen_, SingleThread);
                        return SCORE_MAX;
                    }
                    cO = P ^ fl ^ (1ULL << sq);
                } else {
                    scratch_ptr = &ts.ensure_scratch(ts.scratch_depth++);
                    sd_guard.pushed = true;
                    int imm_score = 0;
                    prep_n = pvs_prepare_moves<SingleThread, IsPV>(
                        P, O, moves, key, nodes_before, depth, alpha, beta, ply, empties,
                        mpc_lvl, prev_sq, mpc_probe_depth, do_etc, child_needs_mo3,
                        has_inv_mo3, inv_mo3, pre_mo3, cfg, eval, ts, *scratch_ptr,
                        best, best_sq, move_index, has_child_mo3, imm_score);
                    if (prep_n < 0) return imm_score;
                    if (prep_n == 0) break;
                    continue;
                }
            } else {
                if (scratch_ptr == nullptr || prep_i >= prep_n) break;
                auto* const list = scratch_ptr->list;
                auto* const sort_key = scratch_ptr->sort_key;
                if (prep_i > 0) {
                    int best_idx = prep_i;
                    uint32_t best_k = static_cast<uint32_t>(sort_key[prep_i] >> 32);
                    for (int j = prep_i + 1; j < prep_n; ++j) {
                        const uint32_t cur_k = static_cast<uint32_t>(sort_key[j] >> 32);
                        if (cur_k > best_k) {
                            best_k = cur_k;
                            best_idx = j;
                        }
                    }
                    if (best_idx != prep_i) std::swap(sort_key[prep_i], sort_key[best_idx]);
                }
                const int idx = static_cast<int>(sort_key[prep_i++] & 0xFFFFFFFFULL);
                sq = list[idx].sq;
                fl = list[idx].fl;
                cP = O ^ fl;
                cO = P ^ fl ^ (1ULL << sq);
                c_moves = list[idx].c_moves;
                child_key = list[idx].key;
                already_prefetched = (child_key != 0ULL);
                if (has_child_mo3 && child_needs_mo3) {
                    child_mo3_ptr = &scratch_ptr->child_mo3[idx];
                }
            }

            const bool need_child_tt = !child_terminal_1_2 && (depth > 1 && (empties - 1 > eg_handoff || depth - 1 < empties - 1));
            if (need_child_tt && child_key == 0ULL) {
                child_key = hash_board(cP, cO);
                tt_.prefetch(child_key);
            } else if (need_child_tt && !already_prefetched) {
                tt_.prefetch(child_key);
            }
            if (child_mo3_ptr == nullptr && child_needs_mo3 &&
                (has_inv_mo3 || pre_mo3 != nullptr || phase > 2)) {
                if (!has_inv_mo3) {
                    const auto cur_mo3 = (pre_mo3 != nullptr)
                        ? *pre_mo3
                        : eval::EndgameMoEval::init_state_v3(P, O);
                    inv_mo3 = eval::EndgameMoEval::invert_v3(cur_mo3);
                    has_inv_mo3 = true;
                }
                child_mo3_local = eval::EndgameMoEval::step_from_inv_v3(inv_mo3, sq, fl);
                child_mo3_ptr = &child_mo3_local;
            }

            const uint8_t sq8 = static_cast<uint8_t>(sq);
            int sc = 0;

            if constexpr (!IsPV) {
                if (__builtin_expect(beta == alpha + 1 && depth == 3 && depth < empties &&
                    ts.ts_collector == nullptr && cfg.disable_lmr, 0)) {
                    sc = pvs_d3_to_d2_rare<SingleThread>(
                        P, O, sq, fl, c_moves, child_key, alpha, ply, empties,
                        mpc_lvl, mpc_probe_depth, cfg, eval, ts);
                    if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
                } else if (beta == alpha + 1 && depth == 4 && empties > 4 &&
                           ts.ts_collector == nullptr && cfg.disable_lmr &&
                           cfg.etc_min_depth > 3 && ts.corr_hist == nullptr) {
                    sc = pvs_d4_to_d3<SingleThread>(
                        P, O, sq, fl, c_moves, child_key, alpha, ply, empties,
                        mpc_lvl, mpc_probe_depth, mpc_t_override, cut_node, cfg, eval, ts);
                    if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
                } else {
                    if constexpr (Eval::kIncremental) {
                        if (!skip_eval_update) eval.make_move(P, O, sq, fl);
                    }
                    if (move_index == 0) {
                        sc = pvs_impl<SingleThread, false>(
                            cP, cO, depth - 1, -beta, -alpha, ply + 1, mpc_lvl, cfg, eval, ts,
                            sq8, c_moves, mpc_probe_depth, mpc_t_override, child_key, child_mo3_ptr, !cut_node);
                        if (std::abs(sc) >= SCORE_ABORT) {
                            if constexpr (Eval::kIncremental) {
                                if (!skip_eval_update) eval.unmake_move(P, O, sq, fl);
                            }
                            return SCORE_ABORT;
                        }
                        sc = -sc;
                    } else if (__builtin_expect(cfg.disable_lmr, 1)) {
                        sc = pvs_impl<SingleThread, false>(
                            cP, cO, depth - 1, -alpha - 1, -alpha, ply + 1, mpc_lvl, cfg, eval, ts,
                            sq8, c_moves, mpc_probe_depth, mpc_t_override, child_key, child_mo3_ptr, !cut_node);
                        if (std::abs(sc) >= SCORE_ABORT) {
                            if constexpr (Eval::kIncremental) {
                                if (!skip_eval_update) eval.unmake_move(P, O, sq, fl);
                            }
                            return SCORE_ABORT;
                        }
                        sc = -sc;
                    } else {
                        sc = pvs_lmr_nws_child<SingleThread>(
                            P, O, all_moves, cP, cO, depth, alpha, ply, empties, move_index,
                            mpc_lvl, prev_sq, sq8, c_moves, mpc_probe_depth, mpc_t_override,
                            child_key, child_mo3_ptr, cut_node, cfg, eval, ts,
                            static_eo, has_static_eval);
                        if (std::abs(sc) >= SCORE_ABORT) {
                            if constexpr (Eval::kIncremental) {
                                if (!skip_eval_update) eval.unmake_move(P, O, sq, fl);
                            }
                            return SCORE_ABORT;
                        }
                    }
                    if constexpr (Eval::kIncremental) {
                        if (!skip_eval_update) eval.unmake_move(P, O, sq, fl);
                    }
                }
            } else {
                if constexpr (Eval::kIncremental) {
                    if (!skip_eval_update) eval.make_move(P, O, sq, fl);
                }
                if (move_index == 0) {
                    sc = pvs_impl<SingleThread, true>(
                        cP, cO, depth - 1, -beta, -alpha, ply + 1, mpc_lvl, cfg, eval, ts,
                        sq8, c_moves, mpc_probe_depth, mpc_t_override, child_key, child_mo3_ptr, false);
                    if (std::abs(sc) >= SCORE_ABORT) {
                        if constexpr (Eval::kIncremental) {
                            if (!skip_eval_update) eval.unmake_move(P, O, sq, fl);
                        }
                        return SCORE_ABORT;
                    }
                    sc = -sc;
                } else {
                    sc = pvs_impl<SingleThread, false>(
                        cP, cO, depth - 1, -alpha - 1, -alpha, ply + 1, mpc_lvl, cfg, eval, ts,
                        sq8, c_moves, mpc_probe_depth, mpc_t_override, child_key, child_mo3_ptr, true);
                    if (std::abs(sc) >= SCORE_ABORT) {
                        if constexpr (Eval::kIncremental) {
                            if (!skip_eval_update) eval.unmake_move(P, O, sq, fl);
                        }
                        return SCORE_ABORT;
                    }
                    sc = -sc;
                    if (sc > alpha && sc < beta) {
                        sc = pvs_impl<SingleThread, true>(
                            cP, cO, depth - 1, -beta, -alpha, ply + 1, mpc_lvl, cfg, eval, ts,
                            sq8, c_moves, mpc_probe_depth, mpc_t_override, child_key, child_mo3_ptr, false);
                        if (std::abs(sc) >= SCORE_ABORT) {
                            if constexpr (Eval::kIncremental) {
                                if (!skip_eval_update) eval.unmake_move(P, O, sq, fl);
                            }
                            return SCORE_ABORT;
                        }
                        sc = -sc;
                    }
                }
                if constexpr (Eval::kIncremental) {
                    if (!skip_eval_update) eval.unmake_move(P, O, sq, fl);
                }
            }

            ++move_index;
            if (sc > best) {
                best = sc;
                best_sq = sq8;
                if (best > alpha) {
                    alpha = best;
                    if (alpha >= beta || best >= SCORE_MAX) {
                        ts.update_killer(ply, sq8);
                        ts.update_history(ply, sq8, depth, true);
                        for (uint64_t fm = failed_mask; fm; fm &= (fm - 1ULL)) {
                            ts.update_history(ply, static_cast<uint8_t>(bb::ctz(fm)), depth, false);
                        }
                        ts.update_countermove(ply, prev_sq, sq8);
                        if (cfg.cmh_scale > 0.0f && prev_sq < 64) {
                            ts.update_cmh(ply, prev_sq, sq8, depth, true);
                            for (uint64_t fm = failed_mask; fm; fm &= (fm - 1ULL)) {
                                ts.update_cmh(ply, prev_sq, static_cast<uint8_t>(bb::ctz(fm)), depth, false);
                            }
                        }
                        break;
                    }
                }
            }
            if (num_failed < 32) {
                ++num_failed;
                failed_mask |= (1ULL << sq8);
            }
        }

        if (__builtin_expect(ts.corr_hist != nullptr || ts.ts_collector != nullptr, 0)) {
            pvs_update_corr_and_ts(P, O, key, all_moves, depth, best, a0, b0, ply, empties,
                                   prev_sq, mpc_probe_depth, has_static_eval, static_eo, cfg, eval, ts);
        }

        const int16_t store_lo = (best > a0)
                                     ? static_cast<int16_t>(std::clamp(best, -SCORE_MAX, SCORE_MAX))
                                     : static_cast<int16_t>(-SCORE_INF);
        const int16_t store_hi = (best < b0)
                                     ? static_cast<int16_t>(std::clamp(best, -SCORE_MAX, SCORE_MAX))
                                     : static_cast<int16_t>(SCORE_INF);
        const uint8_t store_cost = encode_tt_cost(ts.nodes - nodes_before);
        tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                      store_lo, store_hi, best_sq, gen_, SingleThread, store_cost);
        if constexpr (IsPV) {
            if (depth >= 2) {
                pv_tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                                 store_lo, store_hi, best_sq, gen_, SingleThread, store_cost);
            }
        }
        return best;
    }

    int pvs(uint64_t P, uint64_t O, int depth, int alpha, int beta,
            int ply, bool is_pv, uint8_t mpc_lvl,
            const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
            uint8_t prev_sq = MOVE_NONE, uint64_t pre_moves = ~0ULL,
            uint8_t mpc_probe_depth = 0, float mpc_t_override = 0.0f,
            uint64_t pre_key = 0ULL,
            const eval::EndgameMoEval::MoState3* pre_mo3 = nullptr,
            bool cut_node = false) noexcept {
        if (cfg.num_threads <= 1) {
            return is_pv
                ? pvs_impl<true, true>(P, O, depth, alpha, beta, ply, mpc_lvl, cfg, eval, ts,
                                       prev_sq, pre_moves, mpc_probe_depth, mpc_t_override,
                                       pre_key, pre_mo3, cut_node)
                : pvs_impl<true, false>(P, O, depth, alpha, beta, ply, mpc_lvl, cfg, eval, ts,
                                        prev_sq, pre_moves, mpc_probe_depth, mpc_t_override,
                                        pre_key, pre_mo3, cut_node);
        }
        return is_pv
            ? pvs_impl<false, true>(P, O, depth, alpha, beta, ply, mpc_lvl, cfg, eval, ts,
                                    prev_sq, pre_moves, mpc_probe_depth, mpc_t_override,
                                    pre_key, pre_mo3, cut_node)
            : pvs_impl<false, false>(P, O, depth, alpha, beta, ply, mpc_lvl, cfg, eval, ts,
                                     prev_sq, pre_moves, mpc_probe_depth, mpc_t_override,
                                     pre_key, pre_mo3, cut_node);
    }

    TranspositionTable& tt_;
    TranspositionTable  pv_tt_{TranspositionTable::with_buckets(4096)};
    const MpcTable*     mpc_ = nullptr;
    int                 last_real_mid_d_   = 0;
    double              last_real_mid_ms_  = 0.0;
    int                 last_real_mid_ply_ = -1;
    Eval                base_eval_;
    uint8_t             gen_ = 1;
    std::unique_ptr<LocalEndgameTT>              main_local_tt_;
    std::unique_ptr<detail::CorrectionHistory>   main_corr_hist_;
    std::shared_ptr<const eval::EndgameMoEval>   mo_eval_;
    std::shared_ptr<const eval::MidMoEval>       mid_mo_eval_;

    std::atomic<bool> stop_flag_{false};
    std::atomic<bool> shared_in_ladder_{false};
    std::atomic<int>  shared_ladder_stage_{-1};
    std::mutex pool_mtx_;
    std::condition_variable pool_cv_;
    std::condition_variable done_cv_;
    std::vector<std::thread> workers_;
    std::vector<uint64_t> worker_nodes_;
    bool shutdown_ = false;
    uint64_t job_epoch_ = 0;
    uint64_t eval_epoch_ = 0;
    uint64_t aux_epoch_ = 0;
    int active_workers_ = 0;

    uint64_t job_P_ = 0;
    uint64_t job_O_ = 0;
    int job_ply_ = 0;
    int job_target_depth_ = 0;
    SearchConfig job_cfg_{};
    std::chrono::steady_clock::time_point job_deadline_{};
    bool job_has_deadline_ = false;
};

} // namespace p2c::search
