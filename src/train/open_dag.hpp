#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/hash.hpp"
#include "core/types.hpp"
#include "search/mpc.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"
#include "train/ring_buffer.hpp"

namespace p2c::train {

struct CanonBoard {
    uint64_t P = 0ULL;
    uint64_t O = 0ULL;

    bool operator==(const CanonBoard& rhs) const noexcept {
        return P == rhs.P && O == rhs.O;
    }
};

struct CanonBoardHash {
    size_t operator()(const CanonBoard& b) const noexcept {
        return static_cast<size_t>(p2c::hash_board(b.P, b.O));
    }
};

namespace detail {

inline uint64_t flip_vertical_bb(uint64_t x) noexcept {
    return __builtin_bswap64(x);
}

inline uint64_t flip_horizontal_bb(uint64_t x) noexcept {
    x = ((x & 0x5555555555555555ULL) << 1) | ((x >> 1) & 0x5555555555555555ULL);
    x = ((x & 0x3333333333333333ULL) << 2) | ((x >> 2) & 0x3333333333333333ULL);
    x = ((x & 0x0F0F0F0F0F0F0F0FULL) << 4) | ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL);
    return x;
}

inline uint64_t transpose_bb(uint64_t x) noexcept {
    uint64_t t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAULL;
    x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCULL;
    x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ULL;
    x ^= t ^ (t << 28);
    return x;
}

} // namespace detail

// Return the lexicographically smallest (cP, cO) across all 8 D4 symmetries.
inline CanonBoard d4_canonical_board(uint64_t P, uint64_t O) noexcept {
    CanonBoard best{P, O};
    auto relax = [&](uint64_t cP, uint64_t cO) noexcept {
        if (cP < best.P || (cP == best.P && cO < best.O)) {
            best.P = cP;
            best.O = cO;
        }
    };

    const uint64_t pH  = detail::flip_horizontal_bb(P);
    const uint64_t oH  = detail::flip_horizontal_bb(O);
    relax(pH, oH);

    const uint64_t pV  = detail::flip_vertical_bb(P);
    const uint64_t oV  = detail::flip_vertical_bb(O);
    relax(pV, oV);

    const uint64_t pHV = detail::flip_vertical_bb(pH);
    const uint64_t oHV = detail::flip_vertical_bb(oH);
    relax(pHV, oHV);

    const uint64_t pT  = detail::transpose_bb(P);
    const uint64_t oT  = detail::transpose_bb(O);
    relax(pT, oT);

    const uint64_t pTH = detail::flip_horizontal_bb(pT);
    const uint64_t oTH = detail::flip_horizontal_bb(oT);
    relax(pTH, oTH);

    const uint64_t pTV = detail::flip_vertical_bb(pT);
    const uint64_t oTV = detail::flip_vertical_bb(oT);
    relax(pTV, oTV);

    const uint64_t pTHV = detail::flip_vertical_bb(pTH);
    const uint64_t oTHV = detail::flip_vertical_bb(oTH);
    relax(pTHV, oTHV);

    return best;
}

struct OpenDagEdge {
    uint32_t child_idx = 0u;
    bool     is_pass   = false;
};

struct OpenDagNode {
    uint64_t P                = 0ULL;
    uint64_t O                = 0ULL;
    uint32_t edge_begin       = 0u;
    uint32_t edge_end         = 0u;
    bool     is_terminal      = false;
    int32_t  val_score128     = 0;
    int32_t  best_edge_idx    = -1;
    int32_t  sec_edge_idx     = -1;
    int32_t  sec_val_score128 = -SCORE_INF;
};

struct OpenDag {
    int max_ply = 8;
    std::vector<std::vector<OpenDagNode>> layers;      // size = max_ply + 1
    std::vector<std::vector<OpenDagEdge>> layer_edges; // size = max_ply

    uint64_t total_nodes() const noexcept {
        uint64_t s = 0ULL;
        for (const auto& lv : layers) s += static_cast<uint64_t>(lv.size());
        return s;
    }
    uint64_t leaf_nodes() const noexcept {
        return layers.empty() ? 0ULL : static_cast<uint64_t>(layers.back().size());
    }
    uint64_t internal_nodes() const noexcept {
        return total_nodes() - leaf_nodes();
    }
};

// Build exact D4-deduplicated opening DAG from Board::initial() through max_ply (0..9).
inline OpenDag build_open_dag(int max_ply) {
    OpenDag dag{};
    dag.max_ply = std::clamp(max_ply, 0, 9);
    dag.layers.resize(static_cast<size_t>(dag.max_ply + 1));
    dag.layer_edges.resize(static_cast<size_t>(dag.max_ply));

    const Board init = Board::initial();
    const CanonBoard root_cb = d4_canonical_board(init.P, init.O);
    OpenDagNode root{};
    root.P = root_cb.P;
    root.O = root_cb.O;
    dag.layers[0].push_back(root);

    for (int d = 0; d < dag.max_ply; ++d) {
        auto& cur_layer  = dag.layers[static_cast<size_t>(d)];
        auto& nxt_layer  = dag.layers[static_cast<size_t>(d + 1)];
        auto& cur_edges  = dag.layer_edges[static_cast<size_t>(d)];

        std::unordered_map<CanonBoard, uint32_t, CanonBoardHash> next_map;
        next_map.reserve(cur_layer.size() * 8u + 16u);
        cur_edges.reserve(cur_layer.size() * 8u + 16u);

        auto get_or_insert = [&](const CanonBoard& cb) -> uint32_t {
            auto it = next_map.find(cb);
            if (it != next_map.end()) return it->second;
            const uint32_t cid = static_cast<uint32_t>(nxt_layer.size());
            OpenDagNode nd{};
            nd.P = cb.P;
            nd.O = cb.O;
            nxt_layer.push_back(nd);
            next_map.emplace(cb, cid);
            return cid;
        };

        for (auto& u : cur_layer) {
            u.edge_begin = static_cast<uint32_t>(cur_edges.size());
            const uint64_t moves = bb::get_moves(u.P, u.O);
            if (moves == 0ULL) {
                if (bb::get_moves(u.O, u.P) == 0ULL) {
                    u.is_terminal  = true;
                    u.val_score128 = final_disc_diff(u.P, u.O) * SCORE_UNIT;
                } else {
                    const CanonBoard cb = d4_canonical_board(u.O, u.P);
                    const uint32_t cid = get_or_insert(cb);
                    cur_edges.push_back(OpenDagEdge{cid, true});
                }
            } else {
                uint64_t rem = moves;
                while (rem) {
                    const int sq = bb::ctz(rem);
                    rem &= rem - 1;
                    const uint64_t fl = bb::calc_flip(u.P, u.O, sq);
                    const uint64_t cP = u.O ^ fl;
                    const uint64_t cO = u.P ^ fl ^ (1ULL << sq);
                    const CanonBoard cb = d4_canonical_board(cP, cO);
                    const uint32_t cid = get_or_insert(cb);
                    bool dup = false;
                    for (uint32_t ei = u.edge_begin; ei < static_cast<uint32_t>(cur_edges.size()); ++ei) {
                        if (cur_edges[ei].child_idx == cid && !cur_edges[ei].is_pass) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        cur_edges.push_back(OpenDagEdge{cid, false});
                    }
                }
            }
            u.edge_end = static_cast<uint32_t>(cur_edges.size());
        }
    }

    return dag;
}

struct OpenDagConfig {
    int      max_ply          = 8;
    int      leaf_depth       = 12;
    float    mpc_t            = 2.0f;
    bool     disable_lmr      = true;
    int      num_threads      = 4;
    size_t   tt_mb_per_thread = 64;
    uint16_t gen_id           = 9;
};

struct OpenDagStats {
    int      max_ply              = 8;
    uint64_t total_nodes          = 0;
    uint64_t internal_nodes       = 0;
    uint64_t leaf_nodes           = 0;
    uint64_t pair_count           = 0;
    uint64_t total_nodes_searched = 0;
    double   elapsed_sec          = 0.0;
};

// Expand D4 opening DAG, label frontier leaves in parallel (64-leaf TT-reusing chunks),
// perform exact negamax backprop, extract zero-cost opening PairRank pairs, and append to Ring V2.
template <typename Eval>
inline OpenDagStats generate_open_dag_ring(const Eval& base_eval,
                                           const search::MpcTable* mpc,
                                           MmapRingBufferV2& ring_v2,
                                           const OpenDagConfig& cfg,
                                           OpenDag* out_dag = nullptr) {
    const auto t0 = std::chrono::steady_clock::now();

    OpenDag dag = build_open_dag(cfg.max_ply);
    const int max_ply = dag.max_ply;
    auto& leaves = dag.layers[static_cast<size_t>(max_ply)];
    const size_t n_leaves = leaves.size();

    const int nthreads = std::max(1, cfg.num_threads);
    std::atomic<size_t> next_leaf{0u};
    std::vector<uint64_t> t_nodes(static_cast<size_t>(nthreads), 0ULL);

    search::SearchConfig scfg{};
    scfg.max_depth             = std::max(1, cfg.leaf_depth);
    scfg.num_threads           = 1;
    scfg.time_limit_ms         = 0;
    scfg.soft_time_limit_ms    = 0;
    scfg.mpc_enabled           = (mpc != nullptr && cfg.mpc_t > 0.0f);
    scfg.mpc_t_base            = cfg.mpc_t;
    scfg.mpc_level             = scfg.mpc_enabled ? 1u : 0u;
    scfg.multi_stage_mpc       = true;
    scfg.disable_lmr           = cfg.disable_lmr;
    scfg.endgame_exact_empties = 0;
    scfg.endgame_mpc_empties   = 0;

    auto worker_fn = [&](int tid) {
        search::TranspositionTable tt(std::max<size_t>(1u, cfg.tt_mb_per_thread));
        search::SearchEngine<Eval> engine(tt, mpc, base_eval);
        uint64_t local_nodes = 0ULL;
        constexpr size_t kChunk = 64u;
        while (true) {
            const size_t beg = next_leaf.fetch_add(kChunk, std::memory_order_relaxed);
            if (beg >= n_leaves) break;
            const size_t end = std::min(n_leaves, beg + kChunk);
            for (size_t i = beg; i < end; ++i) {
                auto& nd = leaves[i];
                const int emp = 64 - bb::popcount(nd.P | nd.O);
                const int node_ply = std::clamp(60 - emp, 0, 59);
                const auto res = engine.search(nd.P, nd.O, node_ply, scfg);
                nd.val_score128 = std::clamp(res.score, -SCORE_MAX, SCORE_MAX);
                local_nodes += res.nodes;
            }
        }
        t_nodes[static_cast<size_t>(tid)] = local_nodes;
    };

    if (nthreads == 1) {
        worker_fn(0);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(nthreads));
        for (int t = 0; t < nthreads; ++t) workers.emplace_back(worker_fn, t);
        for (auto& th : workers) th.join();
    }

    uint64_t searched_nodes = 0ULL;
    for (uint64_t n : t_nodes) searched_nodes += n;

    // Exact negamax backpropagation from max_ply - 1 down to 0
    for (int d = max_ply - 1; d >= 0; --d) {
        auto& cur_layer = dag.layers[static_cast<size_t>(d)];
        const auto& nxt_layer = dag.layers[static_cast<size_t>(d + 1)];
        const auto& cur_edges = dag.layer_edges[static_cast<size_t>(d)];

        for (auto& u : cur_layer) {
            if (u.is_terminal || u.edge_begin == u.edge_end) {
                u.val_score128 = std::clamp(final_disc_diff(u.P, u.O) * SCORE_UNIT, -SCORE_MAX, SCORE_MAX);
                u.best_edge_idx = -1;
                u.sec_edge_idx  = -1;
                u.sec_val_score128 = -SCORE_INF;
                continue;
            }
            int32_t best_val = -SCORE_INF;
            int32_t sec_val  = -SCORE_INF;
            int32_t best_ei  = -1;
            int32_t sec_ei   = -1;
            for (uint32_t ei = u.edge_begin; ei < u.edge_end; ++ei) {
                const auto& e = cur_edges[ei];
                const int32_t sc = std::clamp(-nxt_layer[e.child_idx].val_score128, -SCORE_MAX, SCORE_MAX);
                if (sc > best_val) {
                    sec_val  = best_val;
                    sec_ei   = best_ei;
                    best_val = sc;
                    best_ei  = static_cast<int32_t>(ei);
                } else if (sc > sec_val) {
                    sec_val = sc;
                    sec_ei  = static_cast<int32_t>(ei);
                }
            }
            u.val_score128     = best_val;
            u.best_edge_idx    = best_ei;
            u.sec_edge_idx     = sec_ei;
            u.sec_val_score128 = sec_val;
        }
    }

    auto weight_for_ply = [max_ply](int d) noexcept -> uint16_t {
        const int dist = max_ply - d;
        if (dist <= 0) return 410u;  // 1.60x (ply == max_ply)
        if (dist == 1) return 820u;  // 3.20x (ply == max_ply - 1)
        if (dist == 2) return 1536u; // 6.00x (ply == max_ply - 2)
        return 2048u;                // 8.00x cap (ply <= max_ply - 3)
    };

    std::vector<Sample32> singles;
    singles.reserve(static_cast<size_t>(dag.total_nodes()));
    std::vector<std::pair<Sample32, Sample32>> pairs;
    pairs.reserve(static_cast<size_t>(dag.internal_nodes()));

    for (int d = 0; d <= max_ply; ++d) {
        const auto& lv = dag.layers[static_cast<size_t>(d)];
        const uint16_t wq = weight_for_ply(d);
        const uint8_t deff = static_cast<uint8_t>(std::min(63, cfg.leaf_depth + (max_ply - d)));
        for (const auto& u : lv) {
            const int emp = 64 - bb::popcount(u.P | u.O);
            const int node_ply = std::clamp(60 - emp, 0, 59);
            const int16_t vq = score128_to_q8(std::clamp(u.val_score128, -SCORE_MAX, SCORE_MAX));
            Sample32 s{};
            s.P            = u.P;
            s.O            = u.O;
            s.leaf_val_q8  = vq;
            s.td_anchor_q8 = vq;
            s.root_q_q8    = 0;
            s.weight_q8    = wq;
            s.ply          = static_cast<uint8_t>(node_ply);
            s.flags        = S32_OFFPOLICY_TRUNC;
            s.depth_eff    = deff;
            s.lambda_q8    = 255u;
            s.gen_id       = cfg.gen_id;
            s.pair_salt    = 0u;
            singles.push_back(s);
        }
    }

    // Zero-cost opening 1-ply sibling PairRank extraction
    for (int d = 0; d < max_ply; ++d) {
        const auto& cur_layer = dag.layers[static_cast<size_t>(d)];
        const auto& nxt_layer = dag.layers[static_cast<size_t>(d + 1)];
        const auto& cur_edges = dag.layer_edges[static_cast<size_t>(d)];
        const uint8_t child_deff = static_cast<uint8_t>(std::min(63, cfg.leaf_depth + (max_ply - (d + 1))));

        for (const auto& u : cur_layer) {
            if (u.best_edge_idx < 0 || u.sec_edge_idx < 0) continue;
            const auto& e1 = cur_edges[static_cast<size_t>(u.best_edge_idx)];
            const auto& e2 = cur_edges[static_cast<size_t>(u.sec_edge_idx)];
            if (e1.child_idx == e2.child_idx || e1.is_pass || e2.is_pass) continue;

            const int best_val = u.val_score128;
            const int sec_val  = u.sec_val_score128;
            const int gap      = best_val - sec_val;
            if (std::abs(best_val) > 12 * SCORE_UNIT) continue;
            if (gap < 1 * SCORE_UNIT || gap > 6 * SCORE_UNIT) continue;

            const int16_t rq1 = score128_to_q8(std::clamp(best_val, -SCORE_MAX, SCORE_MAX));
            const int16_t rq2 = score128_to_q8(std::clamp(sec_val, -SCORE_MAX, SCORE_MAX));
            if (std::abs(static_cast<int>(rq1) - static_cast<int>(rq2)) < 256) continue;

            const auto& c1 = nxt_layer[e1.child_idx];
            const auto& c2 = nxt_layer[e2.child_idx];
            const int c1_ply = std::clamp(60 - (64 - bb::popcount(c1.P | c1.O)), 0, 59);
            const int c2_ply = std::clamp(60 - (64 - bb::popcount(c2.P | c2.O)), 0, 59);
            if (c1_ply != c2_ply) continue;

            const int16_t c1_vq = score128_to_q8(std::clamp(-best_val, -SCORE_MAX, SCORE_MAX));
            const int16_t c2_vq = score128_to_q8(std::clamp(-sec_val, -SCORE_MAX, SCORE_MAX));

            Sample32 s1{};
            s1.P            = c1.P;
            s1.O            = c1.O;
            s1.leaf_val_q8  = c1_vq;
            s1.td_anchor_q8 = c1_vq;
            s1.root_q_q8    = rq1;
            s1.weight_q8    = 410u;
            s1.ply          = static_cast<uint8_t>(c1_ply);
            s1.flags        = S32_ROOT_SIGN_NEG;
            s1.depth_eff    = child_deff;
            s1.lambda_q8    = 255u;
            s1.gen_id       = cfg.gen_id;
            s1.pair_salt    = 1u;

            Sample32 s2{};
            s2.P            = c2.P;
            s2.O            = c2.O;
            s2.leaf_val_q8  = c2_vq;
            s2.td_anchor_q8 = c2_vq;
            s2.root_q_q8    = rq2;
            s2.weight_q8    = 410u;
            s2.ply          = static_cast<uint8_t>(c2_ply);
            s2.flags        = static_cast<uint8_t>(S32_ROOT_SIGN_NEG | S32_PAIR_SECOND);
            s2.depth_eff    = child_deff;
            s2.lambda_q8    = 255u;
            s2.gen_id       = cfg.gen_id;
            s2.pair_salt    = 1u;

            pairs.emplace_back(s1, s2);
        }
    }

    if (!singles.empty() || !pairs.empty()) {
        ring_v2.append_samples(singles, pairs);
    }

    const auto t1 = std::chrono::steady_clock::now();
    OpenDagStats st{};
    st.max_ply              = max_ply;
    st.total_nodes          = dag.total_nodes();
    st.internal_nodes       = dag.internal_nodes();
    st.leaf_nodes           = dag.leaf_nodes();
    st.pair_count           = static_cast<uint64_t>(pairs.size());
    st.total_nodes_searched = searched_nodes;
    st.elapsed_sec          = std::chrono::duration<double>(t1 - t0).count();

    if (out_dag != nullptr) {
        *out_dag = std::move(dag);
    }
    return st;
}

} // namespace p2c::train
