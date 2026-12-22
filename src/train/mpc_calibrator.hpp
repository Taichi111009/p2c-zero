#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/types.hpp"
#include "search/mpc.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"
#include "train/ring_buffer.hpp"

namespace p2c::train {

struct MpcCalibConfig {
    int      max_depth            = 8; // Supports up to 24 (parametric extrapolation from d=0..10)
    int      samples_per_bucket   = 384;
    int      high_depth_samples   = 0; // Deprecated (Step 1B circular 2-stage removed in E10-B)
    int      num_threads          = 4;
    size_t   tt_mb_per_thread     = 16;
    uint64_t seed                 = 0x39CCA11BULL;
    bool     calibrate_endgame    = true;
    int      eg_max_empties       = 22;
    int      eg_samples_per_empty = 192;
    float    eg_k_scale           = 0.78f;
    bool     eg_use_pava          = false;
};

struct MpcCalibResult {
    int pairs_fitted    = 0;
    int eg_pairs_fitted = 0;
    uint64_t nodes      = 0;
    double elapsed_sec  = 0.0;
    double mid_r2       = 0.0;
    double eg_r2        = 0.0;
    search::MpcTable::ParamMid param_mid{};
    search::MpcTable::ParamEg  param_eg{};
    search::MpcTable::UaMpcParams ua_mid{};
    search::MpcTable::UaMpcParams ua_eg{};
    double ua_mid_nll_gain = 0.0;
    double ua_eg_nll_gain  = 0.0;
    double ua_mid_q4_q1    = 1.0;
    double ua_eg_q4_q1     = 1.0;
    std::array<float, search::MpcTable::kNumBuckets> mean_leaf_sigma{};
    std::array<float, search::MpcTable::kNumBuckets> fast_gate_sigma{};
    bool saved          = false;
};

inline std::vector<TrainingSample> collect_calib_pool(const MmapRingBuffer& ring,
                                                      size_t max_scan = 50000,
                                                      uint64_t seed = 0xCA11B001ULL) {
    std::vector<TrainingSample> out;
    const uint64_t sz = ring.size();
    if (sz == 0) return out;
    const size_t target_n = static_cast<size_t>(std::min<uint64_t>(sz, max_scan));
    const size_t scan_budget = static_cast<size_t>(
        std::min<uint64_t>(sz * 8ULL, static_cast<uint64_t>(max_scan) * 12ULL)
    );
    out.reserve(target_n);

    uint64_t st = seed ^ 0x9E3779B97F4A7C15ULL;
    auto rng = [&]() -> uint64_t {
        uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    for (size_t i = 0; i < scan_budget && out.size() < target_n; ++i) {
        const TrainingSample& s = ring.at(rng() % sz);
        if ((s.flags & FLAG_TREESTRAP_NODE) != 0u) continue;
        out.push_back(s);
    }
    return out;
}

// E10-B: Sample from trailing 8M ring window and expand 1 random legal move on 50% of samples
// to match internal non-PV branch variance.
inline std::vector<TrainingSample> collect_calib_pool_v2(const MmapRingBufferV2& ring,
                                                         size_t max_scan = 50000,
                                                         uint64_t seed = 0xCA11B002ULL,
                                                         uint64_t tail_window = 8000000ULL) {
    std::vector<TrainingSample> out;
    const uint64_t sz = ring.size();
    if (sz == 0) return out;
    const uint64_t win_start = (tail_window > 0ULL && sz > tail_window) ? (sz - tail_window) : 0ULL;
    const uint64_t win_len   = sz - win_start;
    const size_t target_n    = static_cast<size_t>(std::min<uint64_t>(win_len, max_scan));
    const size_t scan_budget = static_cast<size_t>(
        std::min<uint64_t>(win_len * 8ULL, static_cast<uint64_t>(max_scan) * 12ULL)
    );
    out.reserve(target_n);

    uint64_t st = seed ^ 0x9E3779B97F4A7C15ULL;
    auto rng = [&]() -> uint64_t {
        uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    for (size_t i = 0; i < scan_budget && out.size() < target_n; ++i) {
        const Sample32& s = ring.at_logical(win_start + (rng() % win_len));
        if (s.weight_q8 == 0u) continue;
        if ((s.flags & S32_IS_LEAF_RESEARCH) != 0u) continue;
        if ((s.flags & S32_OFFPOLICY_TRUNC) != 0u && s.pair_salt == 0u &&
            (s.lambda_q8 == S32_LAM_TS_LOWER || s.lambda_q8 == S32_LAM_TS_UPPER || s.lambda_q8 == S32_LAM_TS_EXACT)) {
            continue;
        }
        if ((s.flags & S32_IS_FORK) != 0u) continue;

        TrainingSample ts{};
        ts.P            = s.P;
        ts.O            = s.O;
        ts.ply          = s.ply;
        ts.search_depth = s.depth_eff;
        ts.gen_id       = s.gen_id;
        out.push_back(ts);
    }
    return out;
}

namespace detail {

inline double quantile_sorted(const std::vector<double>& sorted, double q) noexcept {
    if (sorted.empty()) return 0.0;
    const double pos = q * static_cast<double>(sorted.size() - 1);
    const size_t lo = static_cast<size_t>(pos);
    const size_t hi = std::min(lo + 1, sorted.size() - 1);
    const double frac = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

inline double compute_sigma_target_discs(std::vector<double>& errs_discs) noexcept {
    if (errs_discs.empty()) return 0.0;
    double ss = 0.0;
    for (double e : errs_discs) ss += e * e;
    const double rms = std::sqrt(ss / static_cast<double>(errs_discs.size()));
    std::sort(errs_discs.begin(), errs_discs.end());
    const double q875_pos = quantile_sorted(errs_discs, 0.875);
    const double q875_neg = -quantile_sorted(errs_discs, 0.125);
    const double sig_q = std::max(q875_pos, q875_neg) / 1.15035;
    return std::max(0.5, std::max(rms, sig_q));
}

inline double compute_eg_sigma_target_discs(std::vector<double>& errs_discs) noexcept {
    if (errs_discs.empty()) return 0.0;
    std::sort(errs_discs.begin(), errs_discs.end());
    const double q875_pos = quantile_sorted(errs_discs, 0.875);
    const double q875_neg = -quantile_sorted(errs_discs, 0.125);
    const double sig_q = 0.5 * (q875_pos + q875_neg) / 1.15035;
    return std::max(0.25, sig_q);
}

// Phase E38-B: Outlier-resistant FastGateSigma estimator (units, clamped to [0.5d, 5.0d])
inline float compute_robust_fast_gate_sigma_units(std::vector<double>& errs_units) noexcept {
    if (errs_units.empty()) return 64.0f;
    std::sort(errs_units.begin(), errs_units.end());
    const double q875_pos = quantile_sorted(errs_units, 0.875);
    const double q875_neg = -quantile_sorted(errs_units, 0.125);
    const double sig_q = 0.5 * (q875_pos + q875_neg) / 1.15035;
    const double clip_u = 12.0 * static_cast<double>(SCORE_UNIT);
    double wss = 0.0;
    for (double e : errs_units) {
        const double ec = std::clamp(e, -clip_u, clip_u);
        wss += ec * ec;
    }
    const double sig_wrms = std::sqrt(wss / static_cast<double>(errs_units.size()));
    const double est = (sig_q > 0.0)
        ? std::min(sig_wrms, std::max(sig_q * 1.25, 64.0))
        : sig_wrms;
    return static_cast<float>(std::clamp(est, 64.0, 640.0));
}

// Solve 3x3 symmetric positive-semidefinite linear system A * x = b with tiny ridge
inline bool solve_3x3(double A[3][3], double b[3], double x[3]) noexcept {
    for (int i = 0; i < 3; ++i) A[i][i] += 1.0e-6;
    for (int col = 0; col < 3; ++col) {
        int piv = col;
        for (int r = col + 1; r < 3; ++r) {
            if (std::abs(A[r][col]) > std::abs(A[piv][col])) piv = r;
        }
        if (std::abs(A[piv][col]) < 1.0e-12) return false;
        if (piv != col) {
            for (int c = col; c < 3; ++c) std::swap(A[col][c], A[piv][c]);
            std::swap(b[col], b[piv]);
        }
        const double inv = 1.0 / A[col][col];
        for (int r = col + 1; r < 3; ++r) {
            const double f = A[r][col] * inv;
            for (int c = col; c < 3; ++c) A[r][c] -= f * A[col][c];
            b[r] -= f * b[col];
        }
    }
    for (int i = 2; i >= 0; --i) {
        double s = b[i];
        for (int c = i + 1; c < 3; ++c) s -= A[i][c] * x[c];
        x[i] = s / A[i][i];
    }
    return true;
}

// O(n) stack-based weighted Pool Adjacent Violators Algorithm (non-decreasing)
inline std::vector<double> weighted_pava_nondecreasing(const std::vector<double>& y,
                                                       const std::vector<double>& w) {
    const size_t n = y.size();
    if (n == 0u) return {};
    struct Block {
        double sum_wy = 0.0;
        double sum_w  = 0.0;
        size_t count  = 0u;
        double mean() const noexcept { return (sum_w > 0.0) ? (sum_wy / sum_w) : 0.0; }
    };
    std::vector<Block> blocks;
    blocks.reserve(n);
    for (size_t i = 0u; i < n; ++i) {
        const double wi = (i < w.size() && w[i] > 0.0) ? w[i] : 1.0;
        blocks.push_back(Block{wi * y[i], wi, 1u});
        while (blocks.size() >= 2u) {
            const size_t m = blocks.size();
            if (blocks[m - 2u].mean() > blocks[m - 1u].mean()) {
                blocks[m - 2u].sum_wy += blocks[m - 1u].sum_wy;
                blocks[m - 2u].sum_w  += blocks[m - 1u].sum_w;
                blocks[m - 2u].count  += blocks[m - 1u].count;
                blocks.pop_back();
            } else {
                break;
            }
        }
    }
    std::vector<double> out;
    out.reserve(n);
    for (const auto& b : blocks) {
        const double val = b.mean();
        for (size_t k = 0u; k < b.count; ++k) {
            out.push_back(val);
        }
    }
    return out;
}

inline void fit_faithful_ua_nll(
    const std::vector<std::array<float, search::MpcTable::kUaDim>>& feats,
    const std::vector<double>& z_sq,
    const std::vector<size_t>& group_ids,
    double ridge,
    float s_min,
    float s_max,
    search::MpcTable::UaMpcParams& out_params,
    double& out_oof_nll_gain,
    double& out_q4_q1_ratio) {
    constexpr int kD = search::MpcTable::kUaDim;
    out_params = search::MpcTable::UaMpcParams{{}, s_min, s_max, false};
    out_oof_nll_gain = 0.0;
    out_q4_q1_ratio  = 1.0;

    const size_t n = feats.size();
    if (n < 10u || z_sq.size() != n || group_ids.size() != n) return;
    if (!std::isfinite(s_min) || !std::isfinite(s_max) || s_min < 0.50f || s_min > 1.0f || s_max < 1.0f || s_max > 2.50f) {
        return;
    }

    std::vector<double> z2(n, 1.0);
    double sum_z2_all = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double v = std::isfinite(z_sq[i]) ? z_sq[i] : 1.0;
        z2[i] = std::clamp(v, 0.01, 25.0);
        sum_z2_all += z2[i];
    }
    const double s0_all = std::log(sum_z2_all / static_cast<double>(n));

    auto eval_obj = [&](const std::vector<size_t>& idxs, const std::array<double, kD>& th) -> double {
        const double inv_m = 1.0 / static_cast<double>(idxs.size());
        double sum_nll = 0.0;
        for (size_t idx : idxs) {
            double s = 0.0;
            for (int k = 0; k < kD; ++k) s += th[static_cast<size_t>(k)] * static_cast<double>(feats[idx][static_cast<size_t>(k)]);
            s = std::clamp(s, -12.0, 12.0);
            sum_nll += s + z2[idx] * std::exp(-s);
        }
        double reg = 0.0;
        for (int k = 1; k < kD; ++k) reg += th[static_cast<size_t>(k)] * th[static_cast<size_t>(k)];
        return 0.5 * inv_m * (sum_nll + ridge * reg);
    };

    auto solve_linear = [&](double H[kD][kD], double rhs[kD], double sol[kD]) -> bool {
        for (int col = 0; col < kD; ++col) {
            int piv = col;
            double best = std::abs(H[col][col]);
            for (int r = col + 1; r < kD; ++r) {
                const double av = std::abs(H[r][col]);
                if (av > best) {
                    best = av;
                    piv = r;
                }
            }
            if (!std::isfinite(best) || best < 1.0e-14) return false;
            if (piv != col) {
                for (int c = col; c < kD; ++c) std::swap(H[col][c], H[piv][c]);
                std::swap(rhs[col], rhs[piv]);
            }
            const double inv = 1.0 / H[col][col];
            for (int r = col + 1; r < kD; ++r) {
                const double f = H[r][col] * inv;
                for (int c = col; c < kD; ++c) H[r][c] -= f * H[col][c];
                rhs[r] -= f * rhs[col];
            }
        }
        for (int i = kD - 1; i >= 0; --i) {
            double s = rhs[i];
            for (int c = i + 1; c < kD; ++c) s -= H[i][c] * sol[c];
            sol[i] = s / H[i][i];
            if (!std::isfinite(sol[i])) return false;
        }
        return true;
    };

    auto fit_single = [&](const std::vector<size_t>& idxs, std::array<double, kD>& th) {
        th.fill(0.0);
        if (idxs.empty()) {
            th[0] = s0_all;
            return;
        }
        double sz = 0.0;
        for (size_t idx : idxs) sz += z2[idx];
        th[0] = std::log(sz / static_cast<double>(idxs.size()));
        const double inv_m = 1.0 / static_cast<double>(idxs.size());

        for (int it = 0; it < 25; ++it) {
            const double L0 = eval_obj(idxs, th);
            double g[kD]{};
            double H[kD][kD]{};
            for (size_t idx : idxs) {
                double s = 0.0;
                for (int k = 0; k < kD; ++k) s += th[static_cast<size_t>(k)] * static_cast<double>(feats[idx][static_cast<size_t>(k)]);
                s = std::clamp(s, -12.0, 12.0);
                const double w_exp = z2[idx] * std::exp(-s);
                const double gi = 0.5 * inv_m * (1.0 - w_exp);
                const double hi = 0.5 * inv_m * w_exp;
                for (int j = 0; j < kD; ++j) {
                    const double fj = static_cast<double>(feats[idx][static_cast<size_t>(j)]);
                    g[j] += gi * fj;
                    for (int k = j; k < kD; ++k) {
                        H[j][k] += hi * fj * static_cast<double>(feats[idx][static_cast<size_t>(k)]);
                    }
                }
            }
            for (int j = 0; j < kD; ++j) {
                for (int k = 0; k < j; ++k) H[j][k] = H[k][j];
                if (j >= 1) {
                    g[j] += ridge * inv_m * th[static_cast<size_t>(j)];
                    H[j][j] += ridge * inv_m;
                }
                H[j][j] += 1.0e-8;
            }
            double rhs[kD]{};
            for (int j = 0; j < kD; ++j) rhs[j] = -g[j];
            double delta[kD]{};
            if (!solve_linear(H, rhs, delta)) break;

            double dir = 0.0;
            double max_d = 0.0;
            for (int j = 0; j < kD; ++j) {
                dir += g[j] * delta[j];
                max_d = std::max(max_d, std::abs(delta[j]));
            }
            if (!std::isfinite(dir) || dir >= 0.0 || max_d < 1.0e-8) break;

            double step = 1.0;
            bool accepted = false;
            for (int ls = 0; ls < 20; ++ls) {
                std::array<double, kD> th_try = th;
                for (int j = 0; j < kD; ++j) th_try[static_cast<size_t>(j)] += step * delta[j];
                const double L_try = eval_obj(idxs, th_try);
                if (std::isfinite(L_try) && L_try <= L0 + 1.0e-4 * step * dir) {
                    th = th_try;
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if (!accepted) break;
        }
    };

    // Group 5-fold OOF cross-validation
    std::vector<double> oof_s(n, s0_all);
    for (size_t fold = 0; fold < 5u; ++fold) {
        std::vector<size_t> tr_idxs;
        std::vector<size_t> va_idxs;
        tr_idxs.reserve(n);
        va_idxs.reserve(n / 4u + 1u);
        for (size_t i = 0; i < n; ++i) {
            if ((group_ids[i] % 5u) == fold) va_idxs.push_back(i);
            else tr_idxs.push_back(i);
        }
        if (va_idxs.empty()) continue;
        std::array<double, kD> th_fold{};
        fit_single(tr_idxs, th_fold);
        for (size_t idx : va_idxs) {
            double s = 0.0;
            for (int k = 0; k < kD; ++k) s += th_fold[static_cast<size_t>(k)] * static_cast<double>(feats[idx][static_cast<size_t>(k)]);
            oof_s[idx] = s;
        }
    }

    double sum_nll_null = 0.0;
    double sum_nll_oof  = 0.0;
    const double exp_neg_s0 = std::exp(-std::clamp(s0_all, -12.0, 12.0));
    for (size_t i = 0; i < n; ++i) {
        const double sc0 = std::clamp(s0_all, -12.0, 12.0);
        const double sco = std::clamp(oof_s[i], -12.0, 12.0);
        sum_nll_null += sc0 + z2[i] * exp_neg_s0;
        sum_nll_oof  += sco + z2[i] * std::exp(-sco);
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    out_oof_nll_gain = 0.5 * inv_n * (sum_nll_null - sum_nll_oof);

    std::vector<size_t> ord(n);
    for (size_t i = 0; i < n; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
        return (oof_s[a] != oof_s[b]) ? (oof_s[a] < oof_s[b]) : (a < b);
    });
    const size_t q_cnt = std::max<size_t>(1u, n / 4u);
    double q1_sum = 0.0, q4_sum = 0.0;
    for (size_t k = 0; k < q_cnt; ++k) {
        const double r1 = std::sqrt(std::max(0.0, std::isfinite(z_sq[ord[k]]) ? z_sq[ord[k]] : 1.0));
        const double r4 = std::sqrt(std::max(0.0, std::isfinite(z_sq[ord[n - 1u - k]]) ? z_sq[ord[n - 1u - k]] : 1.0));
        q1_sum += r1;
        q4_sum += r4;
    }
    const double q1_mean = q1_sum / static_cast<double>(q_cnt);
    const double q4_mean = q4_sum / static_cast<double>(q_cnt);
    out_q4_q1_ratio = (q1_mean > 1.0e-12) ? (q4_mean / q1_mean) : 1.0;

    // Final full fit
    std::vector<size_t> all_idxs(n);
    for (size_t i = 0; i < n; ++i) all_idxs[i] = i;
    std::array<double, kD> theta{};
    fit_single(all_idxs, theta);

    // Calibrate intercept theta[0] so mean clipped scale == 1.000
    std::vector<double> base_s(n, 0.0);
    double sum_base = 0.0;
    double b_min = 1.0e30, b_max = -1.0e30;
    for (size_t i = 0; i < n; ++i) {
        double bs = 0.0;
        for (int k = 1; k < kD; ++k) bs += theta[static_cast<size_t>(k)] * static_cast<double>(feats[i][static_cast<size_t>(k)]);
        base_s[i] = bs;
        sum_base += bs;
        b_min = std::min(b_min, bs);
        b_max = std::max(b_max, bs);
    }
    const double c_mid = -sum_base * inv_n;
    double lo = std::min(c_mid - 4.0, -b_max - 1.0);
    double hi = std::max(c_mid + 4.0, -b_min + 1.0);
    auto mean_scale_for_c = [&](double c) -> double {
        double sum_sc = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double sc_arg = std::clamp(0.5 * (c + base_s[i]), -1.5, 1.5);
            const double sc = std::clamp(std::exp(sc_arg), static_cast<double>(s_min), static_cast<double>(s_max));
            sum_sc += sc;
        }
        return sum_sc * inv_n;
    };
    for (int iter = 0; iter < 40; ++iter) {
        const double mid = 0.5 * (lo + hi);
        if (mean_scale_for_c(mid) < 1.0) lo = mid;
        else hi = mid;
    }
    theta[0] = 0.5 * (lo + hi);

    bool all_ok = std::isfinite(out_oof_nll_gain) && std::isfinite(out_q4_q1_ratio);
    for (int k = 0; k < kD; ++k) {
        if (!std::isfinite(theta[static_cast<size_t>(k)])) all_ok = false;
        out_params.w[static_cast<size_t>(k)] = static_cast<float>(theta[static_cast<size_t>(k)]);
    }
    out_params.valid = all_ok && (out_oof_nll_gain > 0.0);
}

} // namespace detail

template <typename Eval>
inline MpcCalibResult calibrate_mpc(const Eval& base_eval,
                                    const std::vector<TrainingSample>& pool,
                                    const std::string& out_csv_path,
                                    const MpcCalibConfig& cfg,
                                    search::MpcTable* out_table = nullptr) {
    MpcCalibResult res{};
    res.mean_leaf_sigma.fill(640.0f);
    res.fast_gate_sigma.fill(640.0f);

    constexpr int kDepthDim = search::MpcTable::kMaxDepth + 1;
    constexpr int kBuckets  = search::MpcTable::kNumBuckets;
    constexpr int kEgMin    = search::MpcTable::kEgMpcMinEmpties;
    constexpr int kEgMaxAll = search::MpcTable::kEgMpcMaxEmpties;
    const int max_d     = std::clamp(cfg.max_depth, 3, search::MpcTable::kMaxDepth);
    const int low_max_d = std::min(max_d, 10);
    const int eg_max    = std::clamp(cfg.eg_max_empties, kEgMin, kEgMaxAll);

    struct CalItem {
        uint64_t P;
        uint64_t O;
        int      ply;
        int      bucket;
    };
    struct EgCalItem {
        uint64_t P;
        uint64_t O;
        int      ply;
        int      empties;
    };

    std::array<int, kBuckets> bucket_cnt{};
    std::vector<CalItem> items;
    items.reserve(static_cast<size_t>(kBuckets * cfg.samples_per_bucket));

    std::array<std::vector<EgCalItem>, kEgMaxAll + 1> eg_buckets{};
    const size_t eg_cand_cap = static_cast<size_t>(std::max(1, cfg.eg_samples_per_empty)) * 6u;

    uint64_t mid_rng_st = cfg.seed ^ 0x517CC1B727220A95ULL;
    auto mid_rng = [&]() -> uint64_t {
        uint64_t z = (mid_rng_st += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    for (const auto& s : pool) {
        if ((s.flags & FLAG_TREESTRAP_NODE) != 0u) continue;
        if (bb::get_moves(s.P, s.O) == 0ULL) continue;
        const int empties = 64 - bb::popcount(s.P | s.O);

        {
            uint64_t mP = s.P;
            uint64_t mO = s.O;
            int m_ply = static_cast<int>(s.ply);
            int m_empties = empties;
            if ((mid_rng() & 1ULL) == 0ULL) {
                const uint64_t moves = bb::get_moves(mP, mO);
                if (moves != 0ULL) {
                    const int cnt = bb::popcount(moves);
                    const int pick = static_cast<int>(mid_rng() % static_cast<uint64_t>(cnt));
                    uint64_t m = moves;
                    for (int k = 0; k < pick; ++k) m &= (m - 1ULL);
                    const int sq = bb::ctz(m);
                    const uint64_t fl = bb::calc_flip_unchecked(mP, mO, sq);
                    const uint64_t cP = mO ^ fl;
                    const uint64_t cO = mP ^ fl ^ (1ULL << sq);
                    const int c_emp = 64 - bb::popcount(cP | cO);
                    if (bb::get_moves(cP, cO) != 0ULL && m_ply < 59 && c_emp > low_max_d + 1) {
                        mP = cP;
                        mO = cO;
                        ++m_ply;
                        m_empties = c_emp;
                    }
                }
            }
            const int pb = std::clamp(m_ply / 10, 0, kBuckets - 1);
            if (bucket_cnt[pb] < cfg.samples_per_bucket && m_empties > low_max_d + 1) {
                items.push_back(CalItem{mP, mO, m_ply, pb});
                ++bucket_cnt[pb];
            }
        }

        if (cfg.calibrate_endgame && empties >= kEgMin && empties <= eg_max &&
            eg_buckets[empties].size() < eg_cand_cap) {
            eg_buckets[empties].push_back(EgCalItem{s.P, s.O, static_cast<int>(s.ply), empties});
        }
    }

    std::vector<EgCalItem> eg_items;
    if (cfg.calibrate_endgame && cfg.eg_samples_per_empty > 0) {
        for (int e = kEgMin; e <= eg_max; ++e) {
            auto& vec = eg_buckets[e];
            if (vec.empty()) continue;
            std::sort(vec.begin(), vec.end(), [](const EgCalItem& a, const EgCalItem& b) {
                return (a.P != b.P) ? (a.P < b.P) : (a.O < b.O);
            });
            vec.erase(std::unique(vec.begin(), vec.end(), [](const EgCalItem& a, const EgCalItem& b) {
                return a.P == b.P && a.O == b.O;
            }), vec.end());

            uint64_t rng_st = cfg.seed ^ (static_cast<uint64_t>(e) * 0x9E3779B97F4A7C15ULL);
            for (size_t i = vec.size(); i > 1; --i) {
                uint64_t z = (rng_st += 0x9E3779B97F4A7C15ULL);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                z ^= (z >> 31);
                const size_t j = static_cast<size_t>(z % i);
                std::swap(vec[i - 1], vec[j]);
            }
            const size_t per_e = static_cast<size_t>(std::max(
                1, (e >= 21) ? std::min(cfg.eg_samples_per_empty, 96) : cfg.eg_samples_per_empty
            ));
            const size_t take = std::min(per_e, vec.size());
            for (size_t i = 0; i < take; ++i) {
                eg_items.push_back(vec[i]);
            }
        }
    }

    if (items.empty() && eg_items.empty()) return res;

    struct UaRawObs {
        size_t item_idx = 0;
        std::array<float, search::MpcTable::kUaDim> f{};
        double err = 0.0;
        int ply = 0;
        int d_or_emp = 0;
    };

    // Residual vectors per (bucket, d, ds_kind: 0=ds0, 1=ds_eg_d2)
    struct ThreadAccum {
        std::array<std::array<std::array<std::vector<double>, 2>, kDepthDim>, kBuckets> mid_errs;
        std::array<std::vector<double>, kEgMaxAll + 1> eg_errs;
        std::vector<UaRawObs> mid_ua_obs;
        std::vector<UaRawObs> eg_ua_obs;
        std::array<double, kBuckets> sig_sum{};
        std::array<int, kBuckets> sig_cnt{};
        std::array<std::vector<double>, kBuckets> fg_errs;
        uint64_t nodes = 0;
    };

    const size_t total_jobs = std::max(items.size(), eg_items.size());
    const int nthreads = std::max(1, std::min<int>(cfg.num_threads, static_cast<int>(total_jobs)));
    std::vector<ThreadAccum> t_acc(static_cast<size_t>(nthreads));

    const auto t0 = std::chrono::steady_clock::now();

    // 1. Clean 1-stage Midgame calibration d = 0..min(max_d, 10) (mpc=OFF, lmr=OFF, tt.clear() per depth)
    if (!items.empty()) {
        std::atomic<size_t> next_idx{0};
        const int n_mid = std::max(1, std::min<int>(nthreads, static_cast<int>(items.size())));
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(n_mid));

        for (int tid = 0; tid < n_mid; ++tid) {
            workers.emplace_back([&, tid]() {
                search::TranspositionTable tt(cfg.tt_mb_per_thread);
                search::SearchEngine<Eval> engine(tt, nullptr, base_eval);
                Eval leaf_ev = base_eval;
                auto& acc = t_acc[static_cast<size_t>(tid)];
                std::array<int, kDepthDim> scores{};
                std::array<bool, kDepthDim> valid{};

                while (true) {
                    const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= items.size()) break;
                    const auto& it = items[i];

                    const auto eo = leaf_ev.evaluate_stateless(it.P, it.O, it.ply);
                    scores[0] = std::clamp<int>(eo.score, -SCORE_MAX, SCORE_MAX);
                    valid[0]  = true;

                    if constexpr (Eval::kHasSigma) {
                        if (eo.sigma > 0) {
                            acc.sig_sum[it.bucket] += static_cast<double>(eo.sigma);
                            ++acc.sig_cnt[it.bucket];
                        }
                    }
                    if constexpr (Eval::kHasFastGate) {
                        const auto fo = leaf_ev.evaluate_stateless_fast(it.P, it.O, it.ply);
                        const double diff = static_cast<double>(eo.score) - static_cast<double>(fo.score);
                        acc.fg_errs[it.bucket].push_back(diff);
                    }

                    for (int d = 1; d <= low_max_d; ++d) {
                        valid[d] = engine.search_single_depth_clean(it.P, it.O, it.ply, d, scores[d], acc.nodes);
                    }

                    const int mob_p = bb::popcount(bb::get_moves(it.P, it.O));
                    std::array<float, search::MpcTable::kUaDim> ua_f{};
                    if (mob_p > 0) {
                        const int mob_o = bb::popcount(bb::get_moves(it.O, it.P));
                        const int emp   = 64 - bb::popcount(it.P | it.O);
                        search::MpcTable::extract_ua_features(it.P, it.O, mob_p, mob_o, emp, scores[0], ua_f.data());
                    }

                    for (int d = 2; d <= low_max_d; ++d) {
                        if (!valid[d] || std::abs(scores[d]) >= 63 * SCORE_UNIT) continue;
                        // ds = 0 (0-ply -> d error)
                        if (valid[0] && std::abs(scores[0]) < 63 * SCORE_UNIT) {
                            const double e0 = static_cast<double>(scores[d] - scores[0]) / 128.0;
                            acc.mid_errs[it.bucket][d][0].push_back(e0);
                        }
                        // ds = eg_d2_shallow_depth(d)
                        const int ds = search::eg_d2_shallow_depth(d);
                        if (ds >= 1 && valid[ds] && std::abs(scores[ds]) < 63 * SCORE_UNIT) {
                            const double eds = static_cast<double>(scores[d] - scores[ds]) / 128.0;
                            acc.mid_errs[it.bucket][d][1].push_back(eds);
                            if (mob_p > 0) {
                                acc.mid_ua_obs.push_back(UaRawObs{i, ua_f, eds, it.ply, d});
                            }
                        }
                    }
                }
            });
        }
        for (auto& th : workers) th.join();
    }

    // 2. Clean Endgame calibration (empties = 15..22, non-MPC/non-LMR shallow with tt.clear(), wipeout-only filter)
    if (cfg.calibrate_endgame && !eg_items.empty()) {
        std::atomic<size_t> next_eg{0};
        const int n_eg = std::max(1, std::min<int>(nthreads, static_cast<int>(eg_items.size())));
        std::vector<std::thread> eg_workers;
        eg_workers.reserve(static_cast<size_t>(n_eg));

        for (int tid = 0; tid < n_eg; ++tid) {
            eg_workers.emplace_back([&, tid]() {
                search::TranspositionTable tt_sh(4);
                search::SearchEngine<Eval> sh_engine(tt_sh, nullptr, base_eval);
                search::TranspositionTable tt_ex(cfg.tt_mb_per_thread);
                Eval leaf_ev = base_eval;
                auto& acc = t_acc[static_cast<size_t>(tid)];

                while (true) {
                    const size_t i = next_eg.fetch_add(1, std::memory_order_relaxed);
                    if (i >= eg_items.size()) break;
                    const auto& it = eg_items[i];

                    const int ds = search::eg_mpc_shallow_depth(it.empties);
                    int x_sc = 0;
                    if (!sh_engine.search_single_depth_clean(it.P, it.O, it.ply, ds, x_sc, acc.nodes)) continue;
                    if (std::abs(x_sc) >= 63 * SCORE_UNIT) continue;

                    int dummy_mv = MOVE_NONE;
                    uint64_t ex_nodes = 0;
                    const int ex_disc = search::solve_endgame_nws(
                        it.P, it.O, tt_ex, static_cast<uint8_t>((i & 63) + 1), dummy_mv, ex_nodes, 0
                    );
                    acc.nodes += ex_nodes;
                    if (std::abs(ex_disc) >= 64) continue;

                    const double err_discs = static_cast<double>(ex_disc * SCORE_UNIT - x_sc) / 128.0;
                    acc.eg_errs[it.empties].push_back(err_discs);

                    const int mob_p = bb::popcount(bb::get_moves(it.P, it.O));
                    if (mob_p > 0) {
                        const int mob_o = bb::popcount(bb::get_moves(it.O, it.P));
                        const auto eo0 = leaf_ev.evaluate_stateless(it.P, it.O, it.ply);
                        std::array<float, search::MpcTable::kUaDim> ua_f{};
                        search::MpcTable::extract_ua_features(it.P, it.O, mob_p, mob_o, it.empties, eo0.score, ua_f.data());
                        acc.eg_ua_obs.push_back(UaRawObs{i, ua_f, err_discs, it.ply, it.empties});
                    }
                }
            });
        }
        for (auto& th : eg_workers) th.join();
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();

    // Merge thread accumulators
    std::array<double, kBuckets> sig_sum{};
    std::array<int, kBuckets> sig_cnt{};
    std::array<std::vector<double>, kBuckets> fg_errs;
    std::array<std::array<std::array<std::vector<double>, 2>, kDepthDim>, kBuckets> mid_errs;
    std::array<std::vector<double>, kEgMaxAll + 1> eg_errs;
    std::vector<UaRawObs> mid_ua_obs;
    std::vector<UaRawObs> eg_ua_obs;

    for (const auto& ta : t_acc) {
        res.nodes += ta.nodes;
        for (int pb = 0; pb < kBuckets; ++pb) {
            sig_sum[pb] += ta.sig_sum[pb];
            sig_cnt[pb] += ta.sig_cnt[pb];
            fg_errs[pb].insert(fg_errs[pb].end(), ta.fg_errs[pb].begin(), ta.fg_errs[pb].end());
            for (int d = 2; d <= low_max_d; ++d) {
                for (int k = 0; k < 2; ++k) {
                    const auto& v = ta.mid_errs[pb][d][k];
                    mid_errs[pb][d][k].insert(mid_errs[pb][d][k].end(), v.begin(), v.end());
                }
            }
        }
        for (int e = kEgMin; e <= eg_max; ++e) {
            const auto& v = ta.eg_errs[e];
            eg_errs[e].insert(eg_errs[e].end(), v.begin(), v.end());
        }
        mid_ua_obs.insert(mid_ua_obs.end(), ta.mid_ua_obs.begin(), ta.mid_ua_obs.end());
        eg_ua_obs.insert(eg_ua_obs.end(), ta.eg_ua_obs.begin(), ta.eg_ua_obs.end());
    }
    auto ua_obs_cmp = [](const UaRawObs& a, const UaRawObs& b) {
        return (a.item_idx != b.item_idx) ? (a.item_idx < b.item_idx) : (a.d_or_emp < b.d_or_emp);
    };
    std::sort(mid_ua_obs.begin(), mid_ua_obs.end(), ua_obs_cmp);
    std::sort(eg_ua_obs.begin(), eg_ua_obs.end(), ua_obs_cmp);

    for (int pb = 0; pb < kBuckets; ++pb) {
        if (sig_cnt[pb] > 0) {
            res.mean_leaf_sigma[pb] = std::max(
                64.0f, static_cast<float>(sig_sum[pb] / static_cast<double>(sig_cnt[pb]))
            );
        }
        if (!fg_errs[pb].empty()) {
            res.fast_gate_sigma[pb] = detail::compute_robust_fast_gate_sigma_units(fg_errs[pb]);
        }
    }

    // Fit parametric midgame sigma model across all clean (pb, d, ds) cells
    struct MidCell {
        double u;
        int d;
        int ds;
        double target; // in discs
    };
    std::vector<MidCell> mid_cells;
    for (int pb = 0; pb < kBuckets; ++pb) {
        const double u = static_cast<double>(pb * 10 + 5) / 60.0;
        for (int d = 2; d <= low_max_d; ++d) {
            if (mid_errs[pb][d][0].size() >= 4u) {
                const double s0 = detail::compute_sigma_target_discs(mid_errs[pb][d][0]);
                mid_cells.push_back(MidCell{u, d, 0, s0});
            }
            const int ds = search::eg_d2_shallow_depth(d);
            if (ds >= 1 && mid_errs[pb][d][1].size() >= 4u) {
                const double s1 = detail::compute_sigma_target_discs(mid_errs[pb][d][1]);
                mid_cells.push_back(MidCell{u, d, ds, s1});
            }
        }
    }

    search::MpcTable table;
    table.set_mean_leaf_sigma(res.mean_leaf_sigma);
    table.set_fast_gate_sigma(res.fast_gate_sigma);

    if (!mid_cells.empty()) {
        auto fit_w_for_ab = [&](double alpha, double beta, double w_out[3]) -> double {
            double A[3][3]{};
            double b[3]{};
            for (const auto& mc : mid_cells) {
                const double g = std::pow(static_cast<double>(std::max(1, mc.d - mc.ds)) / 4.0, alpha)
                               * std::pow(static_cast<double>(mc.ds + 2) / 4.0, -beta);
                const double f[3] = {g, g * mc.u, g * mc.u * mc.u};
                for (int r = 0; r < 3; ++r) {
                    b[r] += f[r] * mc.target;
                    for (int c = 0; c < 3; ++c) A[r][c] += f[r] * f[c];
                }
            }
            if (!detail::solve_3x3(A, b, w_out)) {
                w_out[0] = 1.60; w_out[1] = 0.0; w_out[2] = 0.0;
            }
            double sse = 0.0;
            for (const auto& mc : mid_cells) {
                const double g = std::pow(static_cast<double>(std::max(1, mc.d - mc.ds)) / 4.0, alpha)
                               * std::pow(static_cast<double>(mc.ds + 2) / 4.0, -beta);
                const double base = std::max(0.25, w_out[0] + w_out[1] * mc.u + w_out[2] * mc.u * mc.u);
                const double pred = base * g;
                const double diff = pred - mc.target;
                sse += diff * diff;
            }
            return sse;
        };

        double best_sse = 1.0e30;
        double best_a = 0.35, best_b = 0.15, best_w[3] = {1.60, 0.0, 0.0};
        for (int ia = 0; ia <= 16; ++ia) {
            const double a = 0.15 + 0.025 * static_cast<double>(ia);
            for (int ib = 0; ib <= 16; ++ib) {
                const double b = 0.05 + 0.025 * static_cast<double>(ib);
                double w[3]{};
                const double sse = fit_w_for_ab(a, b, w);
                if (sse < best_sse) {
                    best_sse = sse;
                    best_a = a;
                    best_b = b;
                    best_w[0] = w[0]; best_w[1] = w[1]; best_w[2] = w[2];
                }
            }
        }
        // Local refinement
        double step = 0.01;
        for (int iter = 0; iter < 12; ++iter) {
            for (int da = -1; da <= 1; ++da) {
                for (int db = -1; db <= 1; ++db) {
                    const double a = std::clamp(best_a + da * step, 0.15, 0.55);
                    const double b = std::clamp(best_b + db * step, 0.05, 0.45);
                    double w[3]{};
                    const double sse = fit_w_for_ab(a, b, w);
                    if (sse < best_sse) {
                        best_sse = sse;
                        best_a = a;
                        best_b = b;
                        best_w[0] = w[0]; best_w[1] = w[1]; best_w[2] = w[2];
                    }
                }
            }
            step *= 0.6;
        }
        double mean_t = 0.0;
        for (const auto& mc : mid_cells) mean_t += mc.target;
        mean_t /= static_cast<double>(mid_cells.size());
        double sst = 0.0;
        for (const auto& mc : mid_cells) {
            const double dt = mc.target - mean_t;
            sst += dt * dt;
        }
        res.mid_r2 = (sst > 1.0e-9) ? (1.0 - best_sse / sst) : 1.0;

        res.param_mid = search::MpcTable::ParamMid{
            static_cast<float>(best_w[0]),
            static_cast<float>(best_w[1]),
            static_cast<float>(best_w[2]),
            static_cast<float>(best_a),
            static_cast<float>(best_b),
            1.00f
        };
        table.set_param_mid(res.param_mid);

        for (int pb = 0; pb < kBuckets; ++pb) {
            for (int d = 2; d <= search::MpcTable::kMaxDepth; ++d) {
                const int ds = search::eg_d2_shallow_depth(d);
                const float sig = search::MpcTable::eval_param_mid_units(res.param_mid, pb * 10 + 5, d, ds);
                table.set_entry(pb, d, search::MpcEntry{1.0f, 0.0f, sig, true});
            }
        }
        res.pairs_fitted = static_cast<int>(mid_cells.size());
    }

    if (res.pairs_fitted > 0 && mid_ua_obs.size() >= 200u) {
        std::vector<std::array<float, search::MpcTable::kUaDim>> feats;
        std::vector<double> z_sq;
        std::vector<size_t> group_ids;
        feats.reserve(mid_ua_obs.size());
        z_sq.reserve(mid_ua_obs.size());
        group_ids.reserve(mid_ua_obs.size());
        for (const auto& obs : mid_ua_obs) {
            const int ds = search::eg_d2_shallow_depth(obs.d_or_emp);
            const double base_sig = static_cast<double>(search::MpcTable::eval_param_mid_units(
                res.param_mid, obs.ply, obs.d_or_emp, ds)) / 128.0;
            if (base_sig <= 1.0e-6) continue;
            const double z = obs.err / base_sig;
            feats.push_back(obs.f);
            z_sq.push_back(z * z);
            group_ids.push_back(obs.item_idx);
        }
        detail::fit_faithful_ua_nll(feats, z_sq, group_ids, 40.0, 0.80f, 1.50f,
                                    res.ua_mid, res.ua_mid_nll_gain, res.ua_mid_q4_q1);
        if (res.ua_mid.valid) table.set_ua_mid(res.ua_mid);
    }

    // Fit endgame sigma model across empties = 13..eg_max (E19-A: parity-split weighted PAVA or legacy parametric)
    struct EgCell {
        int emp;
        int ds;
        double target;
        double weight;
    };
    std::vector<EgCell> eg_cells;
    for (int e = kEgMin; e <= eg_max; ++e) {
        if (eg_errs[e].size() >= 8u) {
            const double s = detail::compute_eg_sigma_target_discs(eg_errs[e]);
            eg_cells.push_back(EgCell{e, search::eg_mpc_shallow_depth(e), s, static_cast<double>(eg_errs[e].size())});
        }
    }

    struct ParityPavaLog {
        std::vector<int>    emps;
        std::vector<double> obs;
        std::vector<double> fitted;
        double              r2 = 0.0;
    };
    ParityPavaLog pava_even{}, pava_odd{};

    if (cfg.calibrate_endgame && !eg_cells.empty()) {
        // Phase E21-C: ParamEgV2 deterministic 2D grid (gamma1, gamma2 in [0.15, 0.75], 25x25)
        // + 2-iter log-space weighted Huber IRLS (delta=0.15) for (c0, c_odd).
        struct EgFitPt {
            double y;
            double x1;
            double x2;
            double odd;
            double w;
        };
        std::vector<EgFitPt> pts;
        pts.reserve(eg_cells.size());
        for (const auto& ec : eg_cells) {
            if (ec.target <= 0.1) continue;
            pts.push_back(EgFitPt{
                std::log(ec.target),
                std::log(static_cast<double>(std::max(1, ec.emp - ec.ds)) / 12.0),
                std::log(static_cast<double>(ec.ds + 2) / 4.0),
                ((ec.emp & 1) != 0) ? 1.0 : 0.0,
                std::max(1.0, ec.weight)
            });
        }

        double best_g1 = 0.50;
        double best_g2 = 0.42;
        double best_c0 = 3.50;
        double best_c_odd = 1.00;
        if (!pts.empty()) {
            constexpr double kHuberDelta = 0.15;
            const double kOddLo = std::log(0.85);
            const double kOddHi = std::log(1.25);
            double best_loss = 1.0e300;
            double best_a0 = std::log(3.50);
            double best_a_odd = 0.0;

            const bool full_grid = (pts.size() >= 5u);
            const int n1 = full_grid ? 25 : 1;
            const int n2 = full_grid ? 25 : 1;
            for (int i1 = 0; i1 < n1; ++i1) {
                const double g1 = full_grid ? (0.15 + 0.025 * static_cast<double>(i1)) : 0.50;
                for (int i2 = 0; i2 < n2; ++i2) {
                    const double g2 = full_grid ? (0.15 + 0.025 * static_cast<double>(i2)) : 0.30;
                    double w_ev = 0.0, wr_ev = 0.0;
                    double w_od = 0.0, wr_od = 0.0;
                    for (const auto& pt : pts) {
                        const double r = pt.y - g1 * pt.x1 + g2 * pt.x2;
                        if (pt.odd > 0.5) {
                            w_od += pt.w;
                            wr_od += pt.w * r;
                        } else {
                            w_ev += pt.w;
                            wr_ev += pt.w * r;
                        }
                    }
                    double a_odd = (w_ev > 0.0 && w_od > 0.0)
                        ? std::clamp((wr_od / w_od) - (wr_ev / w_ev), kOddLo, kOddHi)
                        : 0.0;
                    double a0 = (wr_ev + wr_od - a_odd * w_od) / std::max(1.0e-12, w_ev + w_od);

                    for (int iter = 0; iter < 2; ++iter) {
                        double h_ev = 0.0, hr_ev = 0.0;
                        double h_od = 0.0, hr_od = 0.0;
                        for (const auto& pt : pts) {
                            const double r = pt.y - g1 * pt.x1 + g2 * pt.x2;
                            const double e = r - (a0 + a_odd * pt.odd);
                            const double ae = std::abs(e);
                            const double hw = pt.w * ((ae <= kHuberDelta) ? 1.0 : (kHuberDelta / ae));
                            if (pt.odd > 0.5) {
                                h_od += hw;
                                hr_od += hw * r;
                            } else {
                                h_ev += hw;
                                hr_ev += hw * r;
                            }
                        }
                        if (h_ev > 0.0 && h_od > 0.0) {
                            a_odd = std::clamp((hr_od / h_od) - (hr_ev / h_ev), kOddLo, kOddHi);
                            a0 = (hr_ev + hr_od - a_odd * h_od) / (h_ev + h_od);
                        } else {
                            a_odd = 0.0;
                            a0 = (hr_ev + hr_od) / std::max(1.0e-12, h_ev + h_od);
                        }
                    }

                    double loss = 0.0;
                    for (const auto& pt : pts) {
                        const double r = pt.y - g1 * pt.x1 + g2 * pt.x2;
                        const double ae = std::abs(r - (a0 + a_odd * pt.odd));
                        const double hl = (ae <= kHuberDelta)
                            ? (0.5 * ae * ae)
                            : (kHuberDelta * (ae - 0.5 * kHuberDelta));
                        loss += pt.w * hl;
                    }
                    if (loss < best_loss) {
                        best_loss = loss;
                        best_g1 = g1;
                        best_g2 = g2;
                        best_a0 = a0;
                        best_a_odd = a_odd;
                    }
                }
            }
            best_c0 = std::clamp(std::exp(best_a0), 0.5, 12.0);
            best_c_odd = std::clamp(std::exp(best_a_odd), 0.85, 1.25);
        }

        double sum_w = 0.0, sum_wy = 0.0;
        for (const auto& ec : eg_cells) {
            sum_w += ec.weight;
            sum_wy += ec.weight * ec.target;
        }
        const double wmean_t = (sum_w > 0.0) ? (sum_wy / sum_w) : 0.0;
        double best_sse = 0.0, sst = 0.0;
        for (const auto& ec : eg_cells) {
            const double p_mul = ((ec.emp & 1) != 0) ? best_c_odd : 1.0;
            const double pred = best_c0 * p_mul
                              * std::pow(static_cast<double>(std::max(1, ec.emp - ec.ds)) / 12.0, best_g1)
                              * std::pow(static_cast<double>(ec.ds + 2) / 4.0, -best_g2);
            const double diff = pred - ec.target;
            const double dt = ec.target - wmean_t;
            best_sse += ec.weight * diff * diff;
            sst += ec.weight * dt * dt;
        }
        const double param_r2 = (sst > 1.0e-9) ? (1.0 - best_sse / sst) : 1.0;

        const float k_eg_clamped = std::clamp(cfg.eg_k_scale, 0.25f, 2.0f);
        res.param_eg = search::MpcTable::ParamEg{
            static_cast<float>(best_c0),
            static_cast<float>(best_c_odd),
            static_cast<float>(best_g1),
            static_cast<float>(best_g2),
            k_eg_clamped
        };
        table.set_param_eg(res.param_eg);

        if (cfg.eg_use_pava) {
            auto fit_parity_series = [&](int parity, ParityPavaLog& plog) -> double {
                std::vector<double> ys, ws;
                for (const auto& ec : eg_cells) {
                    if ((ec.emp & 1) == parity) {
                        plog.emps.push_back(ec.emp);
                        plog.obs.push_back(ec.target);
                        ys.push_back(ec.target);
                        ws.push_back(ec.weight);
                    }
                }
                if (ys.empty()) return 0.0;
                plog.fitted = detail::weighted_pava_nondecreasing(ys, ws);

                // Compute weighted R2 for this parity series
                double sum_w = 0.0, sum_wy = 0.0;
                for (size_t i = 0u; i < ys.size(); ++i) {
                    sum_w  += ws[i];
                    sum_wy += ws[i] * ys[i];
                }
                const double wmean = (sum_w > 0.0) ? (sum_wy / sum_w) : 0.0;
                double sse = 0.0, sst_p = 0.0;
                for (size_t i = 0u; i < ys.size(); ++i) {
                    const double e_fit = plog.fitted[i] - ys[i];
                    const double e_tot = ys[i] - wmean;
                    sse   += ws[i] * e_fit * e_fit;
                    sst_p += ws[i] * e_tot * e_tot;
                }
                plog.r2 = (sst_p > 1.0e-9) ? (1.0 - sse / sst_p) : 1.0;

                // Populate observed cells with k_eg_clamped * 128 units
                std::array<float, kEgMaxAll + 1> par_sig{};
                std::array<bool,  kEgMaxAll + 1> par_set{};
                for (size_t i = 0u; i < plog.emps.size(); ++i) {
                    const int e = plog.emps[i];
                    const float sig_u = std::max(128.0f, static_cast<float>(plog.fitted[i] * static_cast<double>(k_eg_clamped) * 128.0));
                    par_sig[static_cast<size_t>(e)] = sig_u;
                    par_set[static_cast<size_t>(e)] = true;
                }

                // Fill unobserved same-parity cells across [kEgMin..kEgMaxAll] preserving monotonicity
                const int e_first = plog.emps.front();
                const int e_last  = plog.emps.back();
                const int ds_last = search::eg_mpc_shallow_depth(e_last);
                const float sig_last = par_sig[static_cast<size_t>(e_last)];
                float prev_sig = 0.0f;
                for (int e = kEgMin; e <= kEgMaxAll; ++e) {
                    if ((e & 1) != parity) continue;
                    float sig_e = 0.0f;
                    if (par_set[static_cast<size_t>(e)]) {
                        sig_e = par_sig[static_cast<size_t>(e)];
                    } else if (e < e_first) {
                        const int ds_e = search::eg_mpc_shallow_depth(e);
                        const int ds_f = search::eg_mpc_shallow_depth(e_first);
                        const float ratio = std::sqrt(
                            static_cast<float>(std::max(1, e - ds_e)) /
                            static_cast<float>(std::max(1, e_first - ds_f)));
                        sig_e = std::max(128.0f, std::min(par_sig[static_cast<size_t>(e_first)],
                                                          par_sig[static_cast<size_t>(e_first)] * ratio));
                    } else if (e > e_last) {
                        const int ds_e = search::eg_mpc_shallow_depth(e);
                        const float ratio = std::sqrt(
                            static_cast<float>(std::max(1, e - ds_e)) /
                            static_cast<float>(std::max(1, e_last - ds_last)));
                        sig_e = std::max(128.0f, sig_last * ratio);
                    } else {
                        // Linear interpolation between bracketing observed same-parity cells
                        size_t hi = 0u;
                        while (hi < plog.emps.size() && plog.emps[hi] < e) ++hi;
                        const size_t lo = (hi > 0u) ? (hi - 1u) : 0u;
                        const int e0 = plog.emps[lo], e1 = plog.emps[hi];
                        const float t = (e1 > e0)
                            ? static_cast<float>(e - e0) / static_cast<float>(e1 - e0)
                            : 0.0f;
                        sig_e = par_sig[static_cast<size_t>(e0)] * (1.0f - t)
                              + par_sig[static_cast<size_t>(e1)] * t;
                    }
                    if (prev_sig > 0.0f && sig_e < prev_sig) {
                        sig_e = prev_sig;
                    }
                    prev_sig = sig_e;
                    table.set_eg_entry(e, search::MpcEntry{1.0f, 0.0f, sig_e, true});
                }
                return sse;
            };

            const double sse_even = fit_parity_series(0, pava_even);
            const double sse_odd  = fit_parity_series(1, pava_odd);
            // If one parity had zero observed cells, fill via table.extrapolate_eg_entries()
            table.extrapolate_eg_entries();

            double sum_w_all = 0.0, sum_wy_all = 0.0;
            for (const auto& ec : eg_cells) {
                sum_w_all  += ec.weight;
                sum_wy_all += ec.weight * ec.target;
            }
            const double wmean_all = (sum_w_all > 0.0) ? (sum_wy_all / sum_w_all) : 0.0;
            double sst_all = 0.0;
            for (const auto& ec : eg_cells) {
                const double dt = ec.target - wmean_all;
                sst_all += ec.weight * dt * dt;
            }
            res.eg_r2 = (sst_all > 1.0e-9) ? (1.0 - (sse_even + sse_odd) / sst_all) : 1.0;
        } else {
            res.eg_r2 = param_r2;
            for (int e = kEgMin; e <= kEgMaxAll; ++e) {
                const int ds = search::eg_mpc_shallow_depth(e);
                const float sig = search::MpcTable::eval_param_eg_units(res.param_eg, e, ds);
                table.set_eg_entry(e, search::MpcEntry{1.0f, 0.0f, sig, true});
            }
        }
        res.eg_pairs_fitted = static_cast<int>(eg_cells.size());
    }

    if (res.eg_pairs_fitted > 0 && eg_ua_obs.size() >= 100u) {
        std::vector<std::array<float, search::MpcTable::kUaDim>> feats;
        std::vector<double> z_sq;
        std::vector<size_t> group_ids;
        feats.reserve(eg_ua_obs.size());
        z_sq.reserve(eg_ua_obs.size());
        group_ids.reserve(eg_ua_obs.size());
        for (const auto& obs : eg_ua_obs) {
            const int ds = search::eg_mpc_shallow_depth(obs.d_or_emp);
            const double base_sig = static_cast<double>(table.eg_sigma_units(obs.d_or_emp, ds)) / 128.0;
            if (base_sig <= 1.0e-6) continue;
            const double z = obs.err / base_sig;
            feats.push_back(obs.f);
            z_sq.push_back(z * z);
            group_ids.push_back(obs.item_idx);
        }
        detail::fit_faithful_ua_nll(feats, z_sq, group_ids, 30.0, 0.82f, 1.45f,
                                    res.ua_eg, res.ua_eg_nll_gain, res.ua_eg_q4_q1);
        if (res.ua_eg.valid) table.set_ua_eg(res.ua_eg);
    }

    if (res.pairs_fitted == 0 && res.eg_pairs_fitted == 0) {
        return res;
    }

    std::printf("MPC ParamMid: w=[%.3f, %.3f, %.3f] alpha=%.3f beta=%.3f k_tail=%.2f R2=%.4f (cells=%d)\n",
                res.param_mid.w0, res.param_mid.w1, res.param_mid.w2,
                res.param_mid.alpha, res.param_mid.beta, res.param_mid.k_tail,
                res.mid_r2, res.pairs_fitted);
    for (int pb = 0; pb <= 4; ++pb) {
        std::printf("  bk=%d (ply=%2d): d4=%.2f d8=%.2f d12=%.2f d14=%.2f d16=%.2f discs\n",
                    pb, pb * 10 + 5,
                    table.mid_sigma_units(pb * 10 + 5, 4, search::eg_d2_shallow_depth(4)) / 128.0f,
                    table.mid_sigma_units(pb * 10 + 5, 8, search::eg_d2_shallow_depth(8)) / 128.0f,
                    table.mid_sigma_units(pb * 10 + 5, 12, search::eg_d2_shallow_depth(12)) / 128.0f,
                    table.mid_sigma_units(pb * 10 + 5, 14, search::eg_d2_shallow_depth(14)) / 128.0f,
                    table.mid_sigma_units(pb * 10 + 5, 16, search::eg_d2_shallow_depth(16)) / 128.0f);
    }
    if (res.eg_pairs_fitted > 0) {
        std::printf("MPC ParamEg(%s): c0=%.3f c_odd=%.3f gamma1=%.3f gamma2=%.3f k_eg=%.2f R2=%.4f (cells=%d)\n",
                    cfg.eg_use_pava ? "PAVA" : "Param",
                    res.param_eg.c0, res.param_eg.c_odd, res.param_eg.gamma1, res.param_eg.gamma2,
                    res.param_eg.k_eg, res.eg_r2, res.eg_pairs_fitted);
        if (cfg.eg_use_pava) {
            if (!pava_even.emps.empty()) {
                std::printf("  EG-PAVA Even (R2=%.4f):", pava_even.r2);
                for (size_t i = 0u; i < pava_even.emps.size(); ++i) {
                    std::printf(" %de=%.2f->%.2f", pava_even.emps[i], pava_even.obs[i], pava_even.fitted[i]);
                }
                std::printf("\n");
            }
            if (!pava_odd.emps.empty()) {
                std::printf("  EG-PAVA Odd  (R2=%.4f):", pava_odd.r2);
                for (size_t i = 0u; i < pava_odd.emps.size(); ++i) {
                    std::printf(" %de=%.2f->%.2f", pava_odd.emps[i], pava_odd.obs[i], pava_odd.fitted[i]);
                }
                std::printf("\n");
            }
        }
        std::printf("  eg14=%.2f eg15=%.2f eg16=%.2f eg17=%.2f eg18=%.2f eg19=%.2f eg20=%.2f eg21=%.2f eg22=%.2f eg26=%.2f eg30=%.2f discs\n",
                    table.eg_sigma_units(14, search::eg_mpc_shallow_depth(14)) / 128.0f,
                    table.eg_sigma_units(15, search::eg_mpc_shallow_depth(15)) / 128.0f,
                    table.eg_sigma_units(16, search::eg_mpc_shallow_depth(16)) / 128.0f,
                    table.eg_sigma_units(17, search::eg_mpc_shallow_depth(17)) / 128.0f,
                    table.eg_sigma_units(18, search::eg_mpc_shallow_depth(18)) / 128.0f,
                    table.eg_sigma_units(19, search::eg_mpc_shallow_depth(19)) / 128.0f,
                    table.eg_sigma_units(20, search::eg_mpc_shallow_depth(20)) / 128.0f,
                    table.eg_sigma_units(21, search::eg_mpc_shallow_depth(21)) / 128.0f,
                    table.eg_sigma_units(22, search::eg_mpc_shallow_depth(22)) / 128.0f,
                    table.eg_sigma_units(26, search::eg_mpc_shallow_depth(26)) / 128.0f,
                    table.eg_sigma_units(30, search::eg_mpc_shallow_depth(30)) / 128.0f);
    }
    if (!mid_ua_obs.empty()) {
        std::printf("MPC UA-Mid: n=%zu oof_nll_gain=%+.4f Q4/Q1=%.2fx valid=%d\n",
                    mid_ua_obs.size(), res.ua_mid_nll_gain, res.ua_mid_q4_q1, res.ua_mid.valid ? 1 : 0);
    }
    if (!eg_ua_obs.empty()) {
        std::printf("MPC UA-Eg: n=%zu oof_nll_gain=%+.4f Q4/Q1=%.2fx valid=%d\n",
                    eg_ua_obs.size(), res.ua_eg_nll_gain, res.ua_eg_q4_q1, res.ua_eg.valid ? 1 : 0);
    }

    std::ofstream ofs(out_csv_path);
    if (!ofs) return res;
    ofs << "# P2C-Zero E10-B non-circular parametric MPC table (a=1.0, b=0.0)\n";
    if (res.pairs_fitted > 0) {
        ofs << "# param_mid: " << std::fixed << std::setprecision(5)
            << res.param_mid.w0 << ',' << res.param_mid.w1 << ',' << res.param_mid.w2 << ','
            << res.param_mid.alpha << ',' << res.param_mid.beta << ',' << res.param_mid.k_tail << '\n';
    }
    if (res.eg_pairs_fitted > 0) {
        ofs << "# param_eg: " << std::fixed << std::setprecision(5)
            << res.param_eg.c0 << ',' << res.param_eg.c_odd << ','
            << res.param_eg.gamma1 << ',' << res.param_eg.gamma2 << ','
            << res.param_eg.k_eg << '\n';
    }
    ofs << "# mean_leaf_sigma:";
    for (int pb = 0; pb < kBuckets; ++pb) {
        ofs << ' ' << std::fixed << std::setprecision(2) << res.mean_leaf_sigma[pb];
    }
    ofs << '\n';
    ofs << "# fast_gate_sigma:";
    for (int pb = 0; pb < kBuckets; ++pb) {
        ofs << ' ' << std::fixed << std::setprecision(2) << res.fast_gate_sigma[pb];
    }
    ofs << '\n';
    if (res.ua_mid.valid) {
        ofs << "# ua_mid: " << std::fixed << std::setprecision(6)
            << res.ua_mid.scale_min << ',' << res.ua_mid.scale_max;
        for (int k = 0; k < search::MpcTable::kUaDim; ++k) {
            ofs << ',' << res.ua_mid.w[static_cast<size_t>(k)];
        }
        ofs << '\n';
    }
    if (res.ua_eg.valid) {
        ofs << "# ua_eg: " << std::fixed << std::setprecision(6)
            << res.ua_eg.scale_min << ',' << res.ua_eg.scale_max;
        for (int k = 0; k < search::MpcTable::kUaDim; ++k) {
            ofs << ',' << res.ua_eg.w[static_cast<size_t>(k)];
        }
        ofs << '\n';
    }
    ofs << "ply_bucket,depth,d_shallow,a,b,sigma\n";
    for (int pb = 0; pb < kBuckets; ++pb) {
        for (int d = 2; d <= search::MpcTable::kMaxDepth; ++d) {
            const int ds = search::eg_d2_shallow_depth(d);
            const float sig = search::MpcTable::eval_param_mid_units(res.param_mid, pb * 10 + 5, d, ds);
            ofs << pb << ',' << d << ',' << ds << ','
                << std::fixed << std::setprecision(5) << 1.0f << ','
                << std::setprecision(3) << 0.0f << ','
                << std::setprecision(3) << sig << '\n';
        }
    }
    if (table.has_eg_entries()) {
        for (int e = kEgMin; e <= kEgMaxAll; ++e) {
            search::MpcEntry ee{};
            if (!table.get_eg_entry(e, ee)) continue;
            const int ds = search::eg_mpc_shallow_depth(e);
            ofs << "# eg_mpc: " << e << ',' << ds << ','
                << std::fixed << std::setprecision(6) << ee.a << ','
                << std::setprecision(3) << ee.b << ','
                << std::setprecision(3) << ee.sigma << '\n';
        }
    }
    ofs.flush();
    res.saved = static_cast<bool>(ofs);

    if (out_table != nullptr && res.saved) {
        out_table->load_csv(out_csv_path);
        out_table->set_mean_leaf_sigma(res.mean_leaf_sigma);
        out_table->set_fast_gate_sigma(res.fast_gate_sigma);
    }
    return res;
}

inline bool load_calibrated_mpc(const std::string& csv_path, search::MpcTable& table) {
    if (!table.load_csv(csv_path)) return false;
    std::ifstream ifs(csv_path);
    std::string line;
    while (std::getline(ifs, line)) {
        const std::string prefix = "# mean_leaf_sigma:";
        const std::string fg_prefix = "# fast_gate_sigma:";
        if (line.rfind(prefix, 0) == 0) {
            std::istringstream iss(line.substr(prefix.size()));
            std::array<float, search::MpcTable::kNumBuckets> vals{};
            bool ok = true;
            for (int pb = 0; pb < search::MpcTable::kNumBuckets; ++pb) {
                if (!(iss >> vals[pb])) { ok = false; break; }
            }
            if (ok) table.set_mean_leaf_sigma(vals);
        } else if (line.rfind(fg_prefix, 0) == 0) {
            std::istringstream iss(line.substr(fg_prefix.size()));
            std::array<float, search::MpcTable::kNumBuckets> vals{};
            bool ok = true;
            for (int pb = 0; pb < search::MpcTable::kNumBuckets; ++pb) {
                if (!(iss >> vals[pb])) { ok = false; break; }
            }
            if (ok) table.set_fast_gate_sigma(vals);
        }
    }
    return true;
}

} // namespace p2c::train
