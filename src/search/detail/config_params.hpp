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

