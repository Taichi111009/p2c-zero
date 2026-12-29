#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "core/board.hpp"
#include "core/hash.hpp"
#include "core/types.hpp"
#include "eval/endgame_mo.hpp"
#include "eval/eval_p2core.hpp"
#include "eval/midgame_mo.hpp"
#include "search/mpc.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"
#include "train/ring_buffer.hpp"
#include "train/trainer_p2core.hpp"

namespace p2c::train {

struct ReanalyzeConfig {
    std::vector<std::string> src_rings;
    std::string out_ring;
    std::string ref_weights;
    std::vector<std::string> committee_weights;

    int      ply_min            = 12;
    int      ply_max            = 41;
    int      scan_stride        = 1;
    uint64_t max_positions      = 100000ULL;
    int      search_depth       = 12;
    int      num_threads        = 4;
    size_t   tt_mb_per_thread   = 64;
    float    drift_weight       = 0.50f;
    float    close_floor        = 0.25f;
    uint32_t gen_id             = 999u;
    uint16_t weight_q8          = 256u;
    bool     exclude_val_mod20  = true;
    bool     truncate_out       = true;

    const search::MpcTable*                       mpc          = nullptr;
    std::shared_ptr<const eval::EndgameMoEval>    mo_eval      = nullptr;
    std::shared_ptr<const eval::MidMoEval>        mid_mo_eval  = nullptr;
    search::SearchConfig                          base_search_cfg{};
};

struct ReanalyzeReport {
    bool     ok              = false;
    uint64_t scanned         = 0ULL;
    uint64_t candidates      = 0ULL;
    uint64_t selected        = 0ULL;
    uint64_t relabeled       = 0ULL;
    uint64_t total_nodes     = 0ULL;
    double   mean_comm_std   = 0.0;
    double   mean_abs_shift  = 0.0;
    double   elapsed_sec     = 0.0;
};

inline ReanalyzeReport run_reanalyze_ring(const ReanalyzeConfig& cfg) {
    const auto t0 = std::chrono::steady_clock::now();
    ReanalyzeReport rep{};

    if (cfg.src_rings.empty() || cfg.out_ring.empty() || cfg.ref_weights.empty()) {
        return rep;
    }

    auto ref_w = std::make_shared<eval::P2CoreV3Eval::Weights>();
    if (!ref_w->load(cfg.ref_weights)) {
        std::fprintf(stderr, "Error: reanalyze-ring failed to load ref weights '%s'\n",
                     cfg.ref_weights.c_str());
        return rep;
    }
    eval::P2CoreV3Eval ref_eval(ref_w, true, false);

    std::vector<eval::P2CoreV3Eval> committee_evals;
    committee_evals.reserve(cfg.committee_weights.size());
    for (const auto& cw_path : cfg.committee_weights) {
        if (cw_path.empty()) continue;
        auto cw = std::make_shared<eval::P2CoreV3Eval::Weights>();
        if (!cw->load(cw_path)) {
            std::fprintf(stderr, "Error: reanalyze-ring failed to load committee weights '%s'\n",
                         cw_path.c_str());
            return rep;
        }
        committee_evals.emplace_back(std::move(cw), true, false);
    }

    struct Cand {
        Sample32    s{};
        Ownership16 own{};
        uint64_t    d4_hash  = 0ULL;
        double      priority = 0.0;
        double      comm_std = 0.0;
        double      old_d    = 0.0;
        bool        has_own  = false;
    };

    const uint64_t stride = static_cast<uint64_t>(std::max(1, cfg.scan_stride));
    const int ply_lo = std::clamp(cfg.ply_min, 0, 59);
    const int ply_hi = std::clamp(cfg.ply_max, ply_lo, 59);

    std::unordered_set<uint64_t> seen_h;
    std::vector<Cand> cands;

    // Phase 1a: Scan source rings in order, filter, and D4-deduplicate preserving first occurrence
    for (const auto& rpath : cfg.src_rings) {
        if (rpath.empty()) continue;
        MmapRingBufferV2 r;
        if (!r.open(rpath, 0ULL, false, true)) {
            std::fprintf(stderr, "Error: reanalyze-ring failed to open source ring '%s'\n",
                         rpath.c_str());
            return rep;
        }
        const uint64_t n = r.size();
        const bool has_own = r.has_ownership();
        for (uint64_t i = 0; i < n; i += stride) {
            ++rep.scanned;
            const Sample32& s = r.at_logical(i);
            if (s.weight_q8 == 0u || (s.P == 0ULL && s.O == 0ULL)) continue;
            if (sample_ts_bound_kind(s) != 0) continue;
            const int ply = static_cast<int>(s.ply);
            if (ply < ply_lo || ply > ply_hi) continue;
            if (bb::get_moves(s.P, s.O) == 0ULL) continue;
            const uint64_t h = hash_board_d4_canonical(s.P, s.O);
            if (cfg.exclude_val_mod20 && (h % 20ULL) == 0ULL) continue;
            if (!seen_h.insert(h).second) continue;

            Cand c{};
            c.s       = s;
            c.d4_hash = h;
            if (has_own) {
                c.own     = r.ownership_at_logical(i);
                c.has_own = c.own.valid();
            }
            cands.push_back(c);
        }
        r.close();
    }

    rep.candidates = static_cast<uint64_t>(cands.size());
    if (cands.empty() || cfg.max_positions == 0ULL) {
        rep.ok = true;
        rep.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return rep;
    }

    // Phase 1b: Deterministic parallel committee + drift priority scoring
    const int n_threads = std::max(1, cfg.num_threads);
    const size_t total_cands = cands.size();
    const double drift_w = std::max(0.0, static_cast<double>(cfg.drift_weight));
    const double close_fl = std::clamp(static_cast<double>(cfg.close_floor), 0.05, 1.0);
    const size_t comm_k = committee_evals.size();

    auto score_range = [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
            auto& c = cands[i];
            double old_d = 0.0;
            (void)P2CoreV3Trainer::compute_p2core_sample_weight_and_target(c.s, old_d, true);
            const int ply = std::clamp<int>(static_cast<int>(c.s.ply), 0, eval::P2CoreV3Eval::kNumPlies - 1);
            const double v_ref = static_cast<double>(ref_eval.evaluate_stateless(c.s.P, c.s.O, ply).score) /
                                 static_cast<double>(SCORE_UNIT);
            double mu = v_ref;
            double cstd = 0.0;
            if (comm_k >= 2u) {
                double sum = 0.0;
                double sum2 = 0.0;
                for (size_t k = 0; k < comm_k; ++k) {
                    const double vk = static_cast<double>(
                        committee_evals[k].evaluate_stateless(c.s.P, c.s.O, ply).score) /
                        static_cast<double>(SCORE_UNIT);
                    sum  += vk;
                    sum2 += vk * vk;
                }
                const double inv_k = 1.0 / static_cast<double>(comm_k);
                mu = sum * inv_k;
                cstd = std::sqrt(std::max(0.0, sum2 * inv_k - mu * mu));
            }
            const double ys = mu / 15.0;
            const double close_w = std::max(close_fl, 1.0 / (1.0 + ys * ys));
            c.old_d    = old_d;
            c.comm_std = cstd;
            c.priority = (cstd + drift_w * std::abs(v_ref - old_d)) * close_w;
        }
    };

    if (n_threads <= 1 || total_cands < 64u) {
        score_range(0u, total_cands);
    } else {
        const size_t nt = std::min<size_t>(static_cast<size_t>(n_threads), total_cands);
        std::vector<std::thread> workers;
        workers.reserve(nt);
        for (size_t t = 0; t < nt; ++t) {
            const size_t b = (t * total_cands) / nt;
            const size_t e = ((t + 1u) * total_cands) / nt;
            workers.emplace_back([&, b, e]() { score_range(b, e); });
        }
        for (auto& th : workers) th.join();
    }

    // Phase 1c: Ply-stratified Top-K selection with deterministic d4_hash tie-break & ordering
    std::array<std::vector<size_t>, 60> buckets;
    for (size_t i = 0; i < total_cands; ++i) {
        const int ply = std::clamp<int>(static_cast<int>(cands[i].s.ply), 0, 59);
        buckets[static_cast<size_t>(ply)].push_back(i);
    }

    auto prio_cmp = [&](size_t a, size_t b) {
        if (cands[a].priority != cands[b].priority) return cands[a].priority > cands[b].priority;
        return cands[a].d4_hash < cands[b].d4_hash;
    };

    size_t n_plies = 0u;
    for (auto& bk : buckets) {
        if (!bk.empty()) {
            ++n_plies;
            std::sort(bk.begin(), bk.end(), prio_cmp);
        }
    }

    const size_t target_k = static_cast<size_t>(std::min<uint64_t>(cfg.max_positions, total_cands));
    const size_t quota = (n_plies > 0u) ? std::max<size_t>(1u, target_k / n_plies) : target_k;

    std::vector<size_t> selected_idx;
    std::vector<size_t> leftover_idx;
    selected_idx.reserve(target_k + n_plies);
    leftover_idx.reserve(total_cands);

    for (const auto& bk : buckets) {
        if (bk.empty()) continue;
        const size_t take = std::min(quota, bk.size());
        for (size_t j = 0; j < take; ++j) selected_idx.push_back(bk[j]);
        for (size_t j = take; j < bk.size(); ++j) leftover_idx.push_back(bk[j]);
    }

    if (selected_idx.size() > target_k) {
        std::sort(selected_idx.begin(), selected_idx.end(), prio_cmp);
        selected_idx.resize(target_k);
    } else if (selected_idx.size() < target_k && !leftover_idx.empty()) {
        std::sort(leftover_idx.begin(), leftover_idx.end(), prio_cmp);
        const size_t need = std::min(target_k - selected_idx.size(), leftover_idx.size());
        selected_idx.insert(selected_idx.end(), leftover_idx.begin(),
                            leftover_idx.begin() + static_cast<std::ptrdiff_t>(need));
    }

    std::sort(selected_idx.begin(), selected_idx.end(), [&](size_t a, size_t b) {
        return cands[a].d4_hash < cands[b].d4_hash;
    });

    const size_t M = selected_idx.size();
    rep.selected = static_cast<uint64_t>(M);
    double sum_comm_std = 0.0;
    for (size_t k = 0; k < M; ++k) {
        sum_comm_std += cands[selected_idx[k]].comm_std;
    }
    rep.mean_comm_std = (M > 0u) ? (sum_comm_std / static_cast<double>(M)) : 0.0;

    // Phase 2: Parallel fixed-depth relabel (1T == NT byte-exact)
    std::vector<Sample32> out_samples(M);
    std::vector<Ownership16> out_owns(M);
    std::vector<double> abs_shifts(M, 0.0);
    std::vector<uint64_t> nodes_per_item(M, 0ULL);

    const size_t tt_mb = std::max<size_t>(1u, cfg.tt_mb_per_thread);
    const int depth = std::max(1, cfg.search_depth);
    const uint16_t gen16 = static_cast<uint16_t>(cfg.gen_id & 0xFFFFu);
    std::atomic<size_t> next_k{0u};

    auto relabel_worker = [&]() {
        search::TranspositionTable tt(tt_mb);
        search::SearchEngine<eval::P2CoreV3Eval> eng(tt, cfg.mpc, ref_eval);
        eng.set_endgame_mo(cfg.mo_eval);
        eng.set_midgame_mo(cfg.mid_mo_eval);

        search::SearchConfig scfg = cfg.base_search_cfg;
        scfg.max_depth         = depth;
        scfg.num_threads       = 1;
        scfg.time_limit_ms     = 0;
        scfg.soft_time_limit_ms = 0;
        scfg.mpc_enabled       = (cfg.mpc != nullptr);

        uint32_t local_cnt = 0u;
        while (true) {
            const size_t k = next_k.fetch_add(1u, std::memory_order_relaxed);
            if (k >= M) break;
            const auto& cand = cands[selected_idx[k]];

            if ((local_cnt++ & 15u) == 0u) {
                tt.clear();
            }
            eng.clear_aux_tt();
            const int cply = std::clamp<int>(static_cast<int>(cand.s.ply), 0, 59);
            const auto sr = eng.search(cand.s.P, cand.s.O, cply, scfg);

            const double new_d = std::clamp(
                static_cast<double>(sr.score) / static_cast<double>(SCORE_UNIT),
                -64.0, 64.0);
            const int16_t val_q8 = static_cast<int16_t>(
                std::clamp<int>(static_cast<int>(std::llround(new_d * 256.0)), -16384, 16384));

            Sample32 ns{};
            ns.P            = cand.s.P;
            ns.O            = cand.s.O;
            ns.leaf_val_q8  = val_q8;
            ns.td_anchor_q8 = val_q8;
            ns.root_q_q8    = 0;
            ns.weight_q8    = cfg.weight_q8;
            ns.ply          = cand.s.ply;
            ns.flags        = 0u;
            ns.depth_eff    = static_cast<uint8_t>(std::clamp(sr.exact_endgame ? 64 : sr.completed_depth, 1, 64));
            ns.lambda_q8    = 255u;
            ns.gen_id       = gen16;
            ns.pair_salt    = 0u;

            out_samples[k]    = ns;
            out_owns[k]       = cand.own;
            abs_shifts[k]     = std::abs(new_d - cand.old_d);
            nodes_per_item[k] = sr.nodes;
        }
    };

    const size_t nt_relab = std::min<size_t>(static_cast<size_t>(n_threads), std::max<size_t>(1u, M));
    if (nt_relab <= 1u) {
        relabel_worker();
    } else {
        std::vector<std::thread> workers;
        workers.reserve(nt_relab);
        for (size_t t = 0; t < nt_relab; ++t) {
            workers.emplace_back(relabel_worker);
        }
        for (auto& th : workers) th.join();
    }

    uint64_t total_nodes = 0ULL;
    double sum_shift = 0.0;
    bool any_own_preserved = false;
    for (size_t k = 0; k < M; ++k) {
        total_nodes += nodes_per_item[k];
        sum_shift   += abs_shifts[k];
        if (out_owns[k].valid()) any_own_preserved = true;
    }
    rep.total_nodes    = total_nodes;
    rep.mean_abs_shift = (M > 0u) ? (sum_shift / static_cast<double>(M)) : 0.0;

    // Write output ring atomically in deterministic order
    const uint64_t out_cap = std::max<uint64_t>(2ULL, ((static_cast<uint64_t>(M) + 1ULL) & ~1ULL));
    MmapRingBufferV2 out;
    if (!out.open(cfg.out_ring, out_cap, cfg.truncate_out, false, any_own_preserved)) {
        std::fprintf(stderr, "Error: reanalyze-ring failed to open output ring '%s'\n",
                     cfg.out_ring.c_str());
        return rep;
    }
    out.append_samples(out_samples, {}, any_own_preserved ? &out_owns : nullptr);
    out.set_current_gen(cfg.gen_id);
    out.sync();
    out.close();

    rep.relabeled   = static_cast<uint64_t>(M);
    rep.ok          = true;
    rep.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return rep;
}

} // namespace p2c::train
