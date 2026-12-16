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
#include <string_view>
#include <thread>
#include <vector>

#include "arena/xot.hpp"
#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/types.hpp"
#include "eval/eval_eofm.hpp"
#include "search/mpc.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"

namespace p2c::train {

struct FastGateCalibConfig {
    int    depth          = 8;
    int    target_samples = 250000;
    int    num_threads    = 4;
    size_t tt_mb_per_th   = 32;
    float  mpc_t_base     = 1.45f;
    uint64_t seed         = 0xF6CA11B001ULL;
};

struct FastGateModeSummary {
    uint64_t total_leaves     = 0;
    uint64_t g1_skips         = 0;
    uint64_t g2_skips         = 0;
    uint64_t miscuts          = 0;
    uint64_t volq4_leaves     = 0;
    uint64_t volq4_miscuts    = 0;
    double   exp_disc_loss    = 0.0;
};

struct FastGateCalibResult {
    eval::EoFmEval::FastGateParams params{};
    uint64_t total_collected = 0;
    std::array<FastGateModeSummary, 2> mode_stats{};
    double elapsed_sec = 0.0;
    bool saved = false;
    bool merged = false;
};

inline bool merge_eofm_fg_into_mpc_csv(const std::string& mpc_csv_path,
                                       const eval::EoFmEval::FastGateParams& fg) {
    std::vector<std::string> kept_lines;
    {
        std::ifstream ifs(mpc_csv_path);
        if (!ifs) return false;
        std::string line;
        while (std::getline(ifs, line)) {
            const size_t ns = line.find_first_not_of(" \t");
            constexpr std::string_view kFgPrefix = "# eofm_fg:";
            if (ns != std::string::npos &&
                line.compare(ns, kFgPrefix.size(), kFgPrefix.data(), kFgPrefix.size()) == 0) {
                continue; // replace old # eofm_fg: directives
            }
            kept_lines.push_back(std::move(line));
        }
    }
    std::ofstream ofs(mpc_csv_path);
    if (!ofs) return false;
    for (const auto& l : kept_lines) {
        ofs << l << '\n';
    }
    for (int st = 0; st < eval::EoFmEval::kNumStages; ++st) {
        for (int m = 0; m < 2; ++m) {
            const auto& p = fg.params[static_cast<size_t>(st)][static_cast<size_t>(m)];
            ofs << "# eofm_fg: " << st << ',' << m << ','
                << p.c1_q8 << ',' << p.b1 << ',' << p.c2_q8 << ',' << p.b2 << '\n';
        }
    }
    ofs.flush();
    return static_cast<bool>(ofs);
}

inline FastGateCalibResult calibrate_fastgate(const eval::EoFmEval& base_eval,
                                              const search::MpcTable* mpc,
                                              const std::vector<arena::XotOpening>& openings,
                                              const std::string& out_fg_csv,
                                              const std::string& merge_mpc_csv,
                                              const FastGateCalibConfig& cfg) {
    const auto t0 = std::chrono::steady_clock::now();
    FastGateCalibResult res{};
    if (openings.empty()) return res;

    // 1. Build diverse search roots spanning ply 8..40 (all stages 0..17, empties > 18)
    struct RootPos { Board b; int ply; int depth; };
    std::vector<RootPos> roots;
    {
        uint64_t rng = cfg.seed;
        auto next_u64 = [&]() noexcept -> uint64_t {
            uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        const size_t n_op = std::max<size_t>(1, openings.size());
        for (size_t pass = 0; pass < 3; ++pass) {
            for (size_t oi = 0; oi < n_op; ++oi) {
                Board b = openings[oi].board;
                int ply = openings[oi].ply;
                for (int step = 0; step < 34; ++step) {
                    const uint64_t m = bb::get_moves(b.P, b.O);
                    if (!m) {
                        if (!bb::get_moves(b.O, b.P)) break;
                        b = apply_pass(b);
                        continue;
                    }
                    const int emp = b.empties();
                    if (emp >= 20 && (step == 0 || (next_u64() % 3ULL) == 0ULL)) {
                        const int d = std::min({cfg.depth + static_cast<int>(pass & 1u), emp - 1});
                        if (d >= 4) roots.push_back(RootPos{b, ply, d});
                    }
                    const int cnt = bb::popcount(m);
                    int pick = static_cast<int>(next_u64() % static_cast<uint64_t>(cnt));
                    uint64_t mm = m;
                    for (int k = 0; k < pick; ++k) mm &= (mm - 1);
                    const int sq = bb::ctz(mm);
                    b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                    ++ply;
                }
            }
        }
    }
    if (roots.empty()) return res;

    // 2. Parallel real-search Null-Window leaf collection (FastGate OFF, PVS + MPC)
    const int nth = std::max(1, cfg.num_threads);
    const size_t per_thread_cap = static_cast<size_t>((cfg.target_samples + nth - 1) / nth) + 1024u;
    std::vector<std::vector<search::FastGateLeafSample>> thread_samples(static_cast<size_t>(nth));
    const size_t max_root_evals = std::max<size_t>(roots.size() * 8u, 4096u);
    std::atomic<size_t> next_root{0};
    std::atomic<size_t> total_collected{0};

    auto worker = [&](int tid) {
        search::TranspositionTable tt(std::max<size_t>(8, cfg.tt_mb_per_th));
        search::SearchEngine<eval::EoFmEval> eng(tt, mpc, base_eval);
        search::FastGateTraceCollector col{};
        col.max_samples = per_thread_cap;
        col.stride_mask = 7ULL; // spread samples across different searches/plies
        col.samples.reserve(std::min<size_t>(per_thread_cap, 100000u));

        search::SearchConfig scfg{};
        scfg.endgame_exact_empties = 0;
        scfg.endgame_mpc_empties   = 0;
        scfg.num_threads           = 1;
        scfg.mpc_enabled           = (mpc != nullptr);
        scfg.mpc_level             = 1;
        scfg.mpc_t_base            = cfg.mpc_t_base;
        scfg.multi_stage_mpc       = (mpc != nullptr);
        scfg.static_mpc            = (mpc != nullptr);
        scfg.fast_gate             = false;

        while (col.samples.size() < per_thread_cap &&
               total_collected.load(std::memory_order_relaxed) < static_cast<size_t>(cfg.target_samples)) {
            const size_t ridx = next_root.fetch_add(1, std::memory_order_relaxed);
            if (ridx >= max_root_evals) break;
            const RootPos& rp = roots[ridx % roots.size()];
            scfg.max_depth = rp.depth;
            const size_t before = col.samples.size();
            (void)eng.search(rp.b.P, rp.b.O, rp.ply, scfg, nullptr, &col);
            const size_t added = col.samples.size() - before;
            if (added > 0u) total_collected.fetch_add(added, std::memory_order_relaxed);
        }
        thread_samples[static_cast<size_t>(tid)] = std::move(col.samples);
    };

    if (nth == 1) {
        worker(0);
    } else {
        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(nth));
        for (int t = 0; t < nth; ++t) ths.emplace_back(worker, t);
        for (auto& th : ths) th.join();
    }

    // 3. Bucket collected leaves by [stage][mode]
    constexpr int kSt = eval::EoFmEval::kNumStages;
    std::array<std::array<std::vector<search::FastGateLeafSample>, 2>, kSt> buckets;
    for (int t = 0; t < nth; ++t) {
        for (const auto& s : thread_samples[static_cast<size_t>(t)]) {
            if (s.stage < kSt && s.in_mpc_probe <= 1 && s.empties > 20) {
                buckets[s.stage][s.in_mpc_probe].push_back(s);
                ++res.total_collected;
            }
        }
    }

    // 4. Two-stage sequential binary search for minimal safe (c1_q8, c2_q8) per (stage, mode)
    constexpr int16_t kB1Floor = 58; // ~0.45 disc
    constexpr int16_t kB2Floor = 45; // ~0.35 disc

    auto eval_thresholds = [&](const std::vector<search::FastGateLeafSample>& pool,
                               uint16_t vol_q75_sigma,
                               uint16_t c1_q8, int16_t b1, uint16_t c2_q8, int16_t b2,
                               FastGateModeSummary& out_ms, bool eval_g2) {
        out_ms = FastGateModeSummary{};
        double loss_sum = 0.0;
        for (const auto& s : pool) {
            // Runtime (eval_eofm.hpp) bypasses both Gate-1 and Gate-2 when empties <= 20.
            if (s.empties <= 20) continue;

            ++out_ms.total_leaves;
            const bool is_vq4 = (s.sigma_q >= vol_q75_sigma);
            if (is_vq4) ++out_ms.volq4_leaves;

            const int alpha = static_cast<int>(s.alpha);
            const int beta  = alpha + 1;
            const bool true_low  = (static_cast<int>(s.y_full) <= alpha);
            const bool true_high = (static_cast<int>(s.y_full) >= beta);

            {
                int m1 = ((static_cast<int>(c1_q8) * static_cast<int>(s.sigma_q)) >> 8) + static_cast<int>(b1);
                if (s.empties <= 24) {
                    m1 += (29 - static_cast<int>(s.empties)) * 96;
                } else if (s.empties <= 28) {
                    m1 += (29 - static_cast<int>(s.empties)) * 64;
                }
                const bool c_lo = (static_cast<int>(s.y_s1) + m1 <= alpha);
                const bool c_hi = (static_cast<int>(s.y_s1) - m1 >= beta);
                if (c_lo || c_hi) {
                    ++out_ms.g1_skips;
                    const bool bad = (c_lo && !true_low) || (c_hi && !true_high);
                    if (bad) {
                        ++out_ms.miscuts;
                        if (is_vq4) ++out_ms.volq4_miscuts;
                        const double dl = c_lo
                            ? static_cast<double>(static_cast<int>(s.y_full) - alpha)
                            : static_cast<double>(beta - static_cast<int>(s.y_full));
                        loss_sum += std::max(0.0, dl) / 128.0;
                    }
                    continue;
                }
            }
            if (eval_g2) {
                int m2 = ((static_cast<int>(c2_q8) * static_cast<int>(s.sigma_q)) >> 8) + static_cast<int>(b2);
                if (s.empties <= 24) {
                    m2 += (29 - static_cast<int>(s.empties)) * 48;
                } else if (s.empties <= 28) {
                    m2 += (29 - static_cast<int>(s.empties)) * 32;
                }
                const bool c_lo = (static_cast<int>(s.y_g2) + m2 <= alpha);
                const bool c_hi = (static_cast<int>(s.y_g2) - m2 >= beta);
                if (c_lo || c_hi) {
                    ++out_ms.g2_skips;
                    const bool bad = (c_lo && !true_low) || (c_hi && !true_high);
                    if (bad) {
                        ++out_ms.miscuts;
                        if (is_vq4) ++out_ms.volq4_miscuts;
                        const double dl = c_lo
                            ? static_cast<double>(static_cast<int>(s.y_full) - alpha)
                            : static_cast<double>(beta - static_cast<int>(s.y_full));
                        loss_sum += std::max(0.0, dl) / 128.0;
                    }
                }
            }
        }
        out_ms.exp_disc_loss = out_ms.total_leaves ? (loss_sum / static_cast<double>(out_ms.total_leaves)) : 0.0;
    };

    for (int st = 0; st < kSt; ++st) {
        for (int mode = 0; mode < 2; ++mode) {
            std::vector<search::FastGateLeafSample> pool = buckets[st][mode];
            for (int dist = 2; pool.size() < 1000u && dist <= 12; dist += 2) {
                if (st - dist >= 0) {
                    const auto& src = buckets[st - dist][mode];
                    pool.insert(pool.end(), src.begin(), src.end());
                }
                if (st + dist < kSt) {
                    const auto& src = buckets[st + dist][mode];
                    pool.insert(pool.end(), src.begin(), src.end());
                }
            }
            if (pool.size() < 50u) {
                // Keep safe calibrated fallback if stage had very few midgame/empties>18 leaves
                res.params.params[static_cast<size_t>(st)][static_cast<size_t>(mode)] =
                    eval::EoFmEval::StageGateParams{512, kB1Floor, 384, kB2Floor};
                continue;
            }

            // Compute VolQ4 (top 25% highest sigma_q) threshold
            std::vector<uint16_t> sigs;
            sigs.reserve(pool.size());
            for (const auto& s : pool) sigs.push_back(s.sigma_q);
            const size_t q75_idx = (sigs.size() * 3u) / 4u;
            std::nth_element(sigs.begin(), sigs.begin() + static_cast<std::ptrdiff_t>(q75_idx), sigs.end());
            const uint16_t vol_q75 = sigs[q75_idx];

            double eps_total = (mode == 0)
                ? ((st >= 8 && st <= 17) ? 0.0020 : 0.0030)
                : ((st >= 10 && st <= 15) ? 0.0010 : 0.0015);
            const double eps_g1 = 0.42 * eps_total;

            // Binary search minimal c1_q8 in [0, 4096]
            uint16_t lo1 = 0, hi1 = 4096, best_c1 = 4096;
            while (lo1 <= hi1) {
                const uint16_t mid = static_cast<uint16_t>((static_cast<uint32_t>(lo1) + hi1) / 2u);
                FastGateModeSummary ms{};
                eval_thresholds(pool, vol_q75, mid, kB1Floor, 4096, kB2Floor, ms, false);
                const double r_all = static_cast<double>(ms.miscuts) / static_cast<double>(ms.total_leaves);
                const double r_vq4 = ms.volq4_leaves
                    ? (static_cast<double>(ms.volq4_miscuts) / static_cast<double>(ms.volq4_leaves))
                    : 0.0;
                if (r_all <= eps_g1 && r_vq4 <= 2.0 * eps_g1) {
                    best_c1 = mid;
                    if (mid == 0) break;
                    hi1 = static_cast<uint16_t>(mid - 1);
                } else {
                    if (mid == 4096) break;
                    lo1 = static_cast<uint16_t>(mid + 1);
                }
            }

            // Binary search minimal c2_q8 in [0, 4096] given best_c1
            uint16_t lo2 = 0, hi2 = 4096, best_c2 = 4096;
            while (lo2 <= hi2) {
                const uint16_t mid = static_cast<uint16_t>((static_cast<uint32_t>(lo2) + hi2) / 2u);
                FastGateModeSummary ms{};
                eval_thresholds(pool, vol_q75, best_c1, kB1Floor, mid, kB2Floor, ms, true);
                const double r_all = static_cast<double>(ms.miscuts) / static_cast<double>(ms.total_leaves);
                const double r_vq4 = ms.volq4_leaves
                    ? (static_cast<double>(ms.volq4_miscuts) / static_cast<double>(ms.volq4_leaves))
                    : 0.0;
                if (r_all <= eps_total && r_vq4 <= 2.0 * eps_total) {
                    best_c2 = mid;
                    if (mid == 0) break;
                    hi2 = static_cast<uint16_t>(mid - 1);
                } else {
                    if (mid == 4096) break;
                    lo2 = static_cast<uint16_t>(mid + 1);
                }
            }

            res.params.params[static_cast<size_t>(st)][static_cast<size_t>(mode)] =
                eval::EoFmEval::StageGateParams{best_c1, kB1Floor, best_c2, kB2Floor};
        }
    }

    // 5. Evaluate overall empirical skip/miscut rates on the unpooled leaves
    for (int mode = 0; mode < 2; ++mode) {
        FastGateModeSummary sum_ms{};
        double loss_acc = 0.0;
        for (int st = 0; st < kSt; ++st) {
            const auto& pool = buckets[st][mode];
            if (pool.empty()) continue;
            std::vector<uint16_t> sigs;
            sigs.reserve(pool.size());
            for (const auto& s : pool) sigs.push_back(s.sigma_q);
            const size_t q75_idx = (sigs.size() * 3u) / 4u;
            std::nth_element(sigs.begin(), sigs.begin() + static_cast<std::ptrdiff_t>(q75_idx), sigs.end());
            const auto& p = res.params.params[static_cast<size_t>(st)][static_cast<size_t>(mode)];
            FastGateModeSummary ms{};
            eval_thresholds(pool, sigs[q75_idx], p.c1_q8, p.b1, p.c2_q8, p.b2, ms, true);
            sum_ms.total_leaves  += ms.total_leaves;
            sum_ms.g1_skips      += ms.g1_skips;
            sum_ms.g2_skips      += ms.g2_skips;
            sum_ms.miscuts       += ms.miscuts;
            sum_ms.volq4_leaves  += ms.volq4_leaves;
            sum_ms.volq4_miscuts += ms.volq4_miscuts;
            loss_acc += ms.exp_disc_loss * static_cast<double>(ms.total_leaves);
        }
        sum_ms.exp_disc_loss = sum_ms.total_leaves
            ? (loss_acc / static_cast<double>(sum_ms.total_leaves))
            : 0.0;
        res.mode_stats[static_cast<size_t>(mode)] = sum_ms;
    }

    if (!out_fg_csv.empty()) {
        std::ofstream ofs(out_fg_csv);
        if (ofs) {
            ofs << "# P2C-Zero EoFmEval real-search 2-stage FastGate thresholds\n";
            for (int st = 0; st < kSt; ++st) {
                for (int m = 0; m < 2; ++m) {
                    const auto& p = res.params.params[static_cast<size_t>(st)][static_cast<size_t>(m)];
                    ofs << "# eofm_fg: " << st << ',' << m << ','
                        << p.c1_q8 << ',' << p.b1 << ',' << p.c2_q8 << ',' << p.b2 << '\n';
                }
            }
            ofs.flush();
            res.saved = static_cast<bool>(ofs);
        }
    }
    if (!merge_mpc_csv.empty()) {
        res.merged = merge_eofm_fg_into_mpc_csv(merge_mpc_csv, res.params);
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    return res;
}

} // namespace p2c::train
