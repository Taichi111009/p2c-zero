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
    int      max_depth          = 8; // Supports up to 10 (all 8 eg_d2 pairs)
    int      samples_per_bucket = 128;
    int      num_threads        = 4;
    size_t   tt_mb_per_thread   = 16;
    uint64_t seed               = 0x39CCA11BULL;
};

struct MpcCalibResult {
    int pairs_fitted  = 0;
    uint64_t nodes    = 0;
    double elapsed_sec = 0.0;
    std::array<float, search::MpcTable::kNumBuckets> mean_leaf_sigma{};
    bool saved        = false;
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

    const int max_d = std::clamp(cfg.max_depth, 3, search::MpcTable::kMaxDepth);
    constexpr int kBuckets = search::MpcTable::kNumBuckets;

    struct CalItem {
        uint64_t P;
        uint64_t O;
        int      ply;
        int      bucket;
    };

    std::array<int, kBuckets> bucket_cnt{};
    std::vector<CalItem> items;
    items.reserve(static_cast<size_t>(kBuckets * cfg.samples_per_bucket));

    for (const auto& s : pool) {
        if ((s.flags & FLAG_TREESTRAP_NODE) != 0u) continue;
        const int pb = std::clamp(static_cast<int>(s.ply) / 10, 0, kBuckets - 1);
        if (bucket_cnt[pb] >= cfg.samples_per_bucket) continue;
        const int empties = 64 - bb::popcount(s.P | s.O);
        if (empties <= max_d + 1) continue;
        if (bb::get_moves(s.P, s.O) == 0ULL) continue;
        items.push_back(CalItem{s.P, s.O, static_cast<int>(s.ply), pb});
        ++bucket_cnt[pb];
    }

    if (items.empty()) return res;

    struct PairAccum {
        double sum_x = 0.0;
        double sum_y = 0.0;
        double sum_xx = 0.0;
        double sum_yy = 0.0;
        double sum_xy = 0.0;
        int    cnt = 0;
    };

    struct ThreadAccum {
        std::array<std::array<PairAccum, 16>, kBuckets> stats{};
        std::array<double, kBuckets> sig_sum{};
        std::array<int, kBuckets> sig_cnt{};
        uint64_t nodes = 0;
    };

    const int nthreads = std::max(1, std::min<int>(cfg.num_threads, static_cast<int>(items.size())));
    std::atomic<size_t> next_idx{0};
    std::vector<ThreadAccum> t_acc(static_cast<size_t>(nthreads));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nthreads));

    const auto t0 = std::chrono::steady_clock::now();
    for (int tid = 0; tid < nthreads; ++tid) {
        workers.emplace_back([&, tid]() {
            search::TranspositionTable tt(cfg.tt_mb_per_thread);
            search::SearchEngine<Eval> engine(tt, nullptr, base_eval);
            Eval leaf_ev = base_eval;
            auto& acc = t_acc[static_cast<size_t>(tid)];
            std::array<int, 16> scores{};
            std::array<bool, 16> valid{};

            while (true) {
                const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= items.size()) break;
                const auto& it = items[i];

                if constexpr (Eval::kHasSigma) {
                    const auto eo = leaf_ev.evaluate_stateless(it.P, it.O, it.ply);
                    if (eo.sigma > 0) {
                        acc.sig_sum[it.bucket] += static_cast<double>(eo.sigma);
                        ++acc.sig_cnt[it.bucket];
                    }
                }

                engine.search_depths_for_mpc(it.P, it.O, it.ply, max_d, scores, valid, acc.nodes);
                for (int d = 3; d <= max_d; ++d) {
                    const int ds = search::eg_d2_shallow_depth(d);
                    if (ds < 1 || !valid[d] || !valid[ds]) continue;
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
    const auto t1 = std::chrono::steady_clock::now();
    res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();

    std::array<std::array<PairAccum, 16>, kBuckets> agg{};
    std::array<double, kBuckets> sig_sum{};
    std::array<int, kBuckets> sig_cnt{};
    for (const auto& ta : t_acc) {
        res.nodes += ta.nodes;
        for (int pb = 0; pb < kBuckets; ++pb) {
            sig_sum[pb] += ta.sig_sum[pb];
            sig_cnt[pb] += ta.sig_cnt[pb];
            for (int d = 3; d <= max_d; ++d) {
                const auto& s = ta.stats[pb][d];
                auto& dst = agg[pb][d];
                dst.sum_x  += s.sum_x;
                dst.sum_y  += s.sum_y;
                dst.sum_xx += s.sum_xx;
                dst.sum_yy += s.sum_yy;
                dst.sum_xy += s.sum_xy;
                dst.cnt    += s.cnt;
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

    std::array<std::array<search::MpcEntry, 16>, kBuckets> fitted{};
    for (int pb = 0; pb < kBuckets; ++pb) {
        for (int d = 3; d <= max_d; ++d) {
            const auto& p = agg[pb][d];
            if (p.cnt < 4) continue;
            const double n    = static_cast<double>(p.cnt);
            const double mx   = p.sum_x / n;
            const double my   = p.sum_y / n;
            const double varx = std::max(0.0, (p.sum_xx / n) - mx * mx);
            const double cov  = (p.sum_xy / n) - mx * my;
            const double a    = (varx > 1.0) ? std::clamp(cov / varx, 0.5, 1.5) : 1.0;
            const double b    = my - a * mx;
            // Residual SSE = sum((y - (a*x + b))^2)
            const double sse = p.sum_yy
                             + a * a * p.sum_xx
                             + n * b * b
                             - 2.0 * a * p.sum_xy
                             - 2.0 * b * p.sum_y
                             + 2.0 * a * b * p.sum_x;
            const double mse = std::max(0.0, sse / n);
            const double sig = std::max(64.0, std::sqrt(mse));
            fitted[pb][d] = search::MpcEntry{
                static_cast<float>(a),
                static_cast<float>(b),
                static_cast<float>(sig),
                true
            };
            ++res.pairs_fitted;
        }
    }

    // Fill any sparse/empty buckets from nearest valid bucket for identical d
    for (int pb = 0; pb < kBuckets; ++pb) {
        for (int d = 3; d <= max_d; ++d) {
            if (fitted[pb][d].valid) continue;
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
    }

    std::ofstream ofs(out_csv_path);
    if (!ofs) return res;
    ofs << "# P2C-Zero eg_d2 auto-calibrated MPC table\n";
    ofs << "# mean_leaf_sigma:";
    for (int pb = 0; pb < kBuckets; ++pb) {
        ofs << ' ' << std::fixed << std::setprecision(2) << res.mean_leaf_sigma[pb];
    }
    ofs << '\n';
    ofs << "ply_bucket,depth,d_shallow,a,b,sigma\n";
    for (int pb = 0; pb < kBuckets; ++pb) {
        for (int d = 3; d <= max_d; ++d) {
            const int ds = search::eg_d2_shallow_depth(d);
            const auto& e = fitted[pb][d];
            ofs << pb << ',' << d << ',' << ds << ','
                << std::fixed << std::setprecision(5) << e.a << ','
                << std::setprecision(3) << e.b << ','
                << std::setprecision(3) << e.sigma << '\n';
        }
    }
    ofs.flush();
    res.saved = static_cast<bool>(ofs);

    if (out_table != nullptr && res.saved) {
        out_table->load_csv(out_csv_path);
        out_table->set_mean_leaf_sigma(res.mean_leaf_sigma);
    }
    return res;
}

inline bool load_calibrated_mpc(const std::string& csv_path, search::MpcTable& table) {
    if (!table.load_csv(csv_path)) return false;
    std::ifstream ifs(csv_path);
    std::string line;
    while (std::getline(ifs, line)) {
        const std::string prefix = "# mean_leaf_sigma:";
        if (line.rfind(prefix, 0) == 0) {
            std::istringstream iss(line.substr(prefix.size()));
            std::array<float, search::MpcTable::kNumBuckets> vals{};
            bool ok = true;
            for (int pb = 0; pb < search::MpcTable::kNumBuckets; ++pb) {
                if (!(iss >> vals[pb])) { ok = false; break; }
            }
            if (ok) table.set_mean_leaf_sigma(vals);
            break;
        }
    }
    return true;
}

} // namespace p2c::train
