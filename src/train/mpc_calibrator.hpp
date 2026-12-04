#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "core/bitboard_simd.hpp"
#include "core/types.hpp"
#include "search/mpc.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"
#include "train/ring_buffer.hpp"

namespace p2c::train {

struct MpcCalibConfig {
    int      max_depth            = 8; // Supports up to 16 (two-stage d=11..14 + extrap d=15..16)
    int      samples_per_bucket   = 128;
    int      high_depth_samples   = 32; // Per-bucket samples for Step 1B d=11..max_depth
    int      num_threads          = 4;
    size_t   tt_mb_per_thread     = 16;
    uint64_t seed                 = 0x39CCA11BULL;
    bool     calibrate_endgame    = true;
    int      eg_max_empties       = 22;
    int      eg_samples_per_empty = 192;
};

struct MpcCalibResult {
    int pairs_fitted    = 0;
    int eg_pairs_fitted = 0;
    uint64_t nodes      = 0;
    double elapsed_sec  = 0.0;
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

inline std::vector<TrainingSample> collect_calib_pool_v2(const MmapRingBufferV2& ring,
                                                         size_t max_scan = 50000,
                                                         uint64_t seed = 0xCA11B002ULL) {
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
        const Sample32& s = ring.at(rng() % sz);
        if (s.weight_q8 == 0u) continue;
        if ((s.flags & S32_IS_LEAF_RESEARCH) != 0u) continue;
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

    std::array<int, kBuckets> hi_cnt{};
    std::vector<CalItem> hi_items;
    if (max_d > 10 && cfg.high_depth_samples > 0) {
        hi_items.reserve(static_cast<size_t>(kBuckets * cfg.high_depth_samples));
    }

    std::array<std::vector<EgCalItem>, kEgMaxAll + 1> eg_buckets{};
    const size_t eg_cand_cap = static_cast<size_t>(std::max(1, cfg.eg_samples_per_empty)) * 6u;

    for (const auto& s : pool) {
        if ((s.flags & FLAG_TREESTRAP_NODE) != 0u) continue;
        if (bb::get_moves(s.P, s.O) == 0ULL) continue;
        const int empties = 64 - bb::popcount(s.P | s.O);

        const int pb = std::clamp(static_cast<int>(s.ply) / 10, 0, kBuckets - 1);
        if (bucket_cnt[pb] < cfg.samples_per_bucket && empties > low_max_d + 1) {
            items.push_back(CalItem{s.P, s.O, static_cast<int>(s.ply), pb});
            ++bucket_cnt[pb];
        }
        if (max_d > 10 && cfg.high_depth_samples > 0 &&
            hi_cnt[pb] < cfg.high_depth_samples && empties > max_d + 1) {
            hi_items.push_back(CalItem{s.P, s.O, static_cast<int>(s.ply), pb});
            ++hi_cnt[pb];
        }

        if (cfg.calibrate_endgame && empties >= kEgMin && empties <= eg_max &&
            eg_buckets[empties].size() < eg_cand_cap) {
            eg_buckets[empties].push_back(EgCalItem{s.P, s.O, static_cast<int>(s.ply), empties});
        }
    }

    // Deduplicate & shuffle endgame items deterministically per empties count (cap 21..22 at 64)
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
                1, (e >= 21) ? std::min(cfg.eg_samples_per_empty, 64) : cfg.eg_samples_per_empty
            ));
            const size_t take = std::min(per_e, vec.size());
            for (size_t i = 0; i < take; ++i) {
                eg_items.push_back(vec[i]);
            }
        }
    }

    if (items.empty() && eg_items.empty()) return res;

    struct PairAccum {
        double sum_x = 0.0;
        double sum_y = 0.0;
        double sum_xx = 0.0;
        double sum_yy = 0.0;
        double sum_xy = 0.0;
        int    cnt = 0;
    };

    auto merge_pa = [](PairAccum& dst, const PairAccum& s) {
        dst.sum_x  += s.sum_x;
        dst.sum_y  += s.sum_y;
        dst.sum_xx += s.sum_xx;
        dst.sum_yy += s.sum_yy;
        dst.sum_xy += s.sum_xy;
        dst.cnt    += s.cnt;
    };

    auto fit_ols = [](const PairAccum& p, int min_cnt,
                      double a_lo, double a_hi, double b_abs_max,
                      search::MpcEntry& out) -> bool {
        if (p.cnt < min_cnt) return false;
        const double n    = static_cast<double>(p.cnt);
        const double mx   = p.sum_x / n;
        const double my   = p.sum_y / n;
        const double varx = std::max(0.0, (p.sum_xx / n) - mx * mx);
        const double cov  = (p.sum_xy / n) - mx * my;
        const double a    = (varx > 1.0) ? std::clamp(cov / varx, a_lo, a_hi) : 1.0;
        double b          = my - a * mx;
        if (b_abs_max >= 0.0) {
            b = std::clamp(b, -b_abs_max, b_abs_max);
        }
        // Residual SSE evaluated with clamped (a, b)
        const double sse  = p.sum_yy
                          + a * a * p.sum_xx
                          + n * b * b
                          - 2.0 * a * p.sum_xy
                          - 2.0 * b * p.sum_y
                          + 2.0 * a * b * p.sum_x;
        const double mse  = std::max(0.0, sse / n);
        const double sig  = std::max(64.0, std::sqrt(mse));
        out = search::MpcEntry{
            static_cast<float>(a),
            static_cast<float>(b),
            static_cast<float>(sig),
            true
        };
        return true;
    };

    struct ThreadAccum {
        std::array<std::array<PairAccum, kDepthDim>, kBuckets> stats{};
        std::array<PairAccum, kEgMaxAll + 1> eg_stats{};
        std::array<double, kBuckets> sig_sum{};
        std::array<int, kBuckets> sig_cnt{};
        std::array<double, kBuckets> fg_sse{};
        std::array<int, kBuckets> fg_cnt{};
        uint64_t nodes = 0;
    };

    const size_t total_jobs = std::max({items.size(), hi_items.size(), eg_items.size()});
    const int nthreads = std::max(1, std::min<int>(cfg.num_threads, static_cast<int>(total_jobs)));
    std::vector<ThreadAccum> t_acc(static_cast<size_t>(nthreads));

    const auto t0 = std::chrono::steady_clock::now();

    // 1A. Midgame d = 3..min(max_d, 10) calibration (non-MPC full-width ID)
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

                    if constexpr (Eval::kHasSigma || Eval::kHasFastGate) {
                        const auto eo = leaf_ev.evaluate_stateless(it.P, it.O, it.ply);
                        if constexpr (Eval::kHasSigma) {
                            if (eo.sigma > 0) {
                                acc.sig_sum[it.bucket] += static_cast<double>(eo.sigma);
                                ++acc.sig_cnt[it.bucket];
                            }
                        }
                        if constexpr (Eval::kHasFastGate) {
                            const auto fo = leaf_ev.evaluate_stateless_fast(it.P, it.O, it.ply);
                            const double diff = static_cast<double>(eo.score) - static_cast<double>(fo.score);
                            acc.fg_sse[it.bucket] += diff * diff;
                            ++acc.fg_cnt[it.bucket];
                        }
                    }

                    engine.search_depths_for_mpc(it.P, it.O, it.ply, low_max_d, scores, valid, acc.nodes);
                    for (int d = 2; d <= low_max_d; ++d) {
                        const int ds = search::eg_d2_shallow_depth(d);
                        if (ds < 0 || !valid[d] || !valid[ds]) continue;
                        const double x = static_cast<double>(scores[ds]);
                        const double y = static_cast<double>(scores[d]);
                        auto& pa = acc.stats[it.bucket][d];
                        pa.sum_x  += x;
                        pa.sum_y  += y;
                        pa.sum_xx += x * x;
                        pa.sum_yy += y * y;
                        pa.sum_xy += x * y;
                        ++pa.cnt;
                    }
                }
            });
        }
        for (auto& th : workers) th.join();
    }

    // Fit d=2..low_max_d midgame table & conservatively extrapolate higher depths as bootstrap for Step 1B
    std::array<std::array<PairAccum, kDepthDim>, kBuckets> agg{};
    std::array<double, kBuckets> sig_sum{};
    std::array<int, kBuckets> sig_cnt{};
    std::array<double, kBuckets> fg_sse{};
    std::array<int, kBuckets> fg_cnt{};
    for (const auto& ta : t_acc) {
        for (int pb = 0; pb < kBuckets; ++pb) {
            sig_sum[pb] += ta.sig_sum[pb];
            sig_cnt[pb] += ta.sig_cnt[pb];
            fg_sse[pb]  += ta.fg_sse[pb];
            fg_cnt[pb]  += ta.fg_cnt[pb];
            for (int d = 2; d <= low_max_d; ++d) {
                merge_pa(agg[pb][d], ta.stats[pb][d]);
            }
        }
    }
    if constexpr (Eval::kHasFastGate) {
        bool need_extra = false;
        for (int pb = 0; pb < kBuckets; ++pb) {
            if (fg_cnt[pb] == 0) { need_extra = true; break; }
        }
        if (need_extra) {
            Eval extra_ev = base_eval;
            const int cap = std::max(1, cfg.samples_per_bucket);
            for (const auto& s : pool) {
                if ((s.flags & FLAG_TREESTRAP_NODE) != 0u) continue;
                if (bb::get_moves(s.P, s.O) == 0ULL) continue;
                const int pb = std::clamp(static_cast<int>(s.ply) / 10, 0, kBuckets - 1);
                if (fg_cnt[pb] >= cap) continue;
                const auto eo = extra_ev.evaluate_stateless(s.P, s.O, static_cast<int>(s.ply));
                const auto fo = extra_ev.evaluate_stateless_fast(s.P, s.O, static_cast<int>(s.ply));
                const double diff = static_cast<double>(eo.score) - static_cast<double>(fo.score);
                fg_sse[pb] += diff * diff;
                ++fg_cnt[pb];
            }
        }
        for (int pb = 0; pb < kBuckets; ++pb) {
            if (fg_cnt[pb] > 0) {
                res.fast_gate_sigma[pb] = std::max(
                    64.0f, static_cast<float>(std::sqrt(fg_sse[pb] / static_cast<double>(fg_cnt[pb])))
                );
            }
        }
    }
    for (int pb = 0; pb < kBuckets; ++pb) {
        if (sig_cnt[pb] > 0) {
            res.mean_leaf_sigma[pb] = std::max(
                64.0f, static_cast<float>(sig_sum[pb] / static_cast<double>(sig_cnt[pb]))
            );
        }
    }

    std::array<std::array<search::MpcEntry, kDepthDim>, kBuckets> fitted{};
    for (int pb = 0; pb < kBuckets; ++pb) {
        for (int d = 2; d <= low_max_d; ++d) {
            if (fit_ols(agg[pb][d], 4, 0.50, 1.50, -1.0, fitted[pb][d])) {
                ++res.pairs_fitted;
            }
        }
    }

    search::MpcTable table;
    table.set_mean_leaf_sigma(res.mean_leaf_sigma);
    if (res.pairs_fitted > 0) {
        for (int pb = 0; pb < kBuckets; ++pb) {
            for (int d = 2; d <= low_max_d; ++d) {
                if (!fitted[pb][d].valid) {
                    int best_dist = 999;
                    for (int qb = 0; qb < kBuckets; ++qb) {
                        if (fitted[qb][d].valid && std::abs(qb - pb) < best_dist) {
                            best_dist = std::abs(qb - pb);
                            fitted[pb][d] = fitted[qb][d];
                        }
                    }
                    if (!fitted[pb][d].valid) {
                        fitted[pb][d] = search::MpcEntry{1.0f, 0.0f, 320.0f, true};
                    }
                }
                table.set_entry(pb, d, fitted[pb][d]);
            }
        }
        table.extrapolate_high_depths();
    }

    // 1B. Two-stage empirical d = 11..max_d calibration using wide MPC t=2.40 (y) vs ds with MPC t=1.55 (x)
    if (max_d > 10 && !hi_items.empty() && res.pairs_fitted > 0) {
        int ds_max = 0;
        for (int d = 11; d <= max_d; ++d) {
            ds_max = std::max(ds_max, search::eg_d2_shallow_depth(d));
        }
        std::atomic<size_t> next_hi{0};
        const int n_hi = std::max(1, std::min<int>(nthreads, static_cast<int>(hi_items.size())));
        std::vector<std::thread> hi_workers;
        hi_workers.reserve(static_cast<size_t>(n_hi));

        for (int tid = 0; tid < n_hi; ++tid) {
            hi_workers.emplace_back([&, tid]() {
                search::TranspositionTable tt_x(4);
                search::SearchEngine<Eval> sh_engine(tt_x, &table, base_eval);
                search::TranspositionTable tt_y(cfg.tt_mb_per_thread);
                search::SearchEngine<Eval> deep_engine(tt_y, &table, base_eval);
                auto& acc = t_acc[static_cast<size_t>(tid)];
                std::array<int, kDepthDim> x_scores{};
                std::array<bool, kDepthDim> x_valid{};
                std::array<int, kDepthDim> y_scores{};
                std::array<bool, kDepthDim> y_valid{};

                while (true) {
                    const size_t i = next_hi.fetch_add(1, std::memory_order_relaxed);
                    if (i >= hi_items.size()) break;
                    const auto& it = hi_items[i];

                    if (ds_max >= 5) {
                        sh_engine.search_depths_for_mpc_with_table(
                            it.P, it.O, it.ply, ds_max, 1.55f, x_scores, x_valid, acc.nodes
                        );
                    } else {
                        sh_engine.search_depths_for_mpc(
                            it.P, it.O, it.ply, ds_max, x_scores, x_valid, acc.nodes
                        );
                    }
                    deep_engine.search_depths_for_mpc_with_table(
                        it.P, it.O, it.ply, max_d, 2.40f, y_scores, y_valid, acc.nodes
                    );

                    for (int d = 11; d <= max_d; ++d) {
                        const int ds = search::eg_d2_shallow_depth(d);
                        if (ds < 1 || !y_valid[d] || !x_valid[ds]) continue;
                        const double x = static_cast<double>(x_scores[ds]);
                        const double y = static_cast<double>(y_scores[d]);
                        auto& pa = acc.stats[it.bucket][d];
                        pa.sum_x  += x;
                        pa.sum_y  += y;
                        pa.sum_xx += x * x;
                        pa.sum_yy += y * y;
                        pa.sum_xy += x * y;
                        ++pa.cnt;
                    }
                }
            });
        }
        for (auto& th : hi_workers) th.join();

        for (const auto& ta : t_acc) {
            for (int pb = 0; pb < kBuckets; ++pb) {
                for (int d = 11; d <= max_d; ++d) {
                    merge_pa(agg[pb][d], ta.stats[pb][d]);
                }
            }
        }
        for (int pb = 0; pb < kBuckets; ++pb) {
            for (int d = 11; d <= max_d; ++d) {
                if (fit_ols(agg[pb][d], 8, 0.75, 1.30, -1.0, fitted[pb][d])) {
                    ++res.pairs_fitted;
                }
            }
        }
        for (int d = 11; d <= max_d; ++d) {
            bool any_valid = false;
            for (int pb = 0; pb < kBuckets; ++pb) {
                if (fitted[pb][d].valid) { any_valid = true; break; }
            }
            if (!any_valid) continue;
            for (int pb = 0; pb < kBuckets; ++pb) {
                if (!fitted[pb][d].valid) {
                    int best_dist = 999;
                    for (int qb = 0; qb < kBuckets; ++qb) {
                        if (fitted[qb][d].valid && std::abs(qb - pb) < best_dist) {
                            best_dist = std::abs(qb - pb);
                            fitted[pb][d] = fitted[qb][d];
                        }
                    }
                }
                if (fitted[pb][d].valid) {
                    table.set_entry(pb, d, fitted[pb][d]);
                }
            }
        }
        table.clear_entries_above(max_d);
        table.extrapolate_high_depths();
    }

    // 2. Endgame MPC calibration (close games |diff| <= 24, separate TTs, recursive midgame MPC for ds >= 5)
    if (cfg.calibrate_endgame && !eg_items.empty()) {
        std::atomic<size_t> next_eg{0};
        const int n_eg = std::max(1, std::min<int>(nthreads, static_cast<int>(eg_items.size())));
        const search::MpcTable* const mid_mpc_ptr = (res.pairs_fitted > 0) ? &table : nullptr;
        std::vector<std::thread> eg_workers;
        eg_workers.reserve(static_cast<size_t>(n_eg));

        for (int tid = 0; tid < n_eg; ++tid) {
            eg_workers.emplace_back([&, tid]() {
                search::TranspositionTable tt_sh(4);
                search::SearchEngine<Eval> sh_engine(tt_sh, mid_mpc_ptr, base_eval);
                search::TranspositionTable tt_ex(cfg.tt_mb_per_thread);
                auto& acc = t_acc[static_cast<size_t>(tid)];

                while (true) {
                    const size_t i = next_eg.fetch_add(1, std::memory_order_relaxed);
                    if (i >= eg_items.size()) break;
                    const auto& it = eg_items[i];

                    const int ds = search::eg_mpc_shallow_depth(it.empties);
                    const bool use_mid_mpc = (mid_mpc_ptr != nullptr && ds >= 5);
                    const int x_sc = sh_engine.search_fixed_depth_for_eg_calib(
                        it.P, it.O, it.ply, ds, use_mid_mpc, 1.55f, acc.nodes
                    );
                    if (std::abs(x_sc) > 24 * SCORE_UNIT) continue;

                    int dummy_mv = MOVE_NONE;
                    uint64_t ex_nodes = 0;
                    const int ex_disc = search::solve_endgame_nws(
                        it.P, it.O, tt_ex, static_cast<uint8_t>((i & 63) + 1), dummy_mv, ex_nodes, 0
                    );
                    acc.nodes += ex_nodes;
                    if (std::abs(ex_disc) > 24) continue;

                    const double x = static_cast<double>(x_sc);
                    const double y = static_cast<double>(ex_disc * SCORE_UNIT);
                    auto& pa = acc.eg_stats[it.empties];
                    pa.sum_x  += x;
                    pa.sum_y  += y;
                    pa.sum_xx += x * x;
                    pa.sum_yy += y * y;
                    pa.sum_xy += x * y;
                    ++pa.cnt;
                }
            });
        }
        for (auto& th : eg_workers) th.join();
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();

    std::array<PairAccum, kEgMaxAll + 1> eg_agg{};
    for (const auto& ta : t_acc) {
        res.nodes += ta.nodes;
        for (int e = kEgMin; e <= eg_max; ++e) {
            merge_pa(eg_agg[e], ta.eg_stats[e]);
        }
    }

    if (cfg.calibrate_endgame) {
        for (int e = kEgMin; e <= eg_max; ++e) {
            search::MpcEntry ee{};
            if (fit_ols(eg_agg[e], 12, 0.85, 1.15, 128.0, ee)) {
                table.set_eg_entry(e, ee);
                ++res.eg_pairs_fitted;
            }
        }
        if (res.pairs_fitted > 0 || res.eg_pairs_fitted > 0) {
            table.extrapolate_eg_entries();
        }
    }

    if (res.pairs_fitted == 0 && res.eg_pairs_fitted == 0) {
        return res;
    }

    std::ofstream ofs(out_csv_path);
    if (!ofs) return res;
    ofs << "# P2C-Zero eg_d2 auto-calibrated MPC table (midgame d=2..16 + endgame 15..30)\n";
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
    ofs << "ply_bucket,depth,d_shallow,a,b,sigma\n";
    for (int pb = 0; pb < kBuckets; ++pb) {
        for (int d = 2; d <= search::MpcTable::kMaxDepth; ++d) {
            search::MpcEntry e{};
            if (!table.get_entry(pb * 10, d, e)) continue;
            const int ds = search::eg_d2_shallow_depth(d);
            ofs << pb << ',' << d << ',' << ds << ','
                << std::fixed << std::setprecision(5) << e.a << ','
                << std::setprecision(3) << e.b << ','
                << std::setprecision(3) << e.sigma << '\n';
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
