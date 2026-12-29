// Responsibility: P2CoreTrainerT static constants, D4/parent projection maps,
// FP32 hierarchical residual storage, validation cache structs, and shared TrainCtx.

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
    static constexpr bool kHasSurplus        = EvalT::kHasSurplus;
    static constexpr bool kHasGlobalFeats    = EvalT::kHasGlobalFeats;
    static constexpr bool kHasQuadBilinear   = EvalT::kHasQuadBilinear;
    static constexpr int  kSurplusStates     = EvalT::kSurplusStates;
    static constexpr int  kParityStates      = EvalT::kParityStates;
    static constexpr int  kPotMobStates      = EvalT::kPotMobStates;
    static constexpr int  kEdgeStabStates    = EvalT::kEdgeStabStates;
    static constexpr int  kGlobalExtraStates = kParityStates + kPotMobStates + kEdgeStabStates; // 114
    static constexpr int  kQuadBilinearDim   = EvalT::kQuadBilinearDim;
    static constexpr std::array<uint8_t, kParityStates> kParityCanon = {
        0, 1, 1, 3, 1, 5, 3, 7, 1, 3, 5, 7, 3, 7, 7, 15
    };
    static constexpr int  kNumCoarse     = 6;

    explicit P2CoreTrainerT(uint64_t seed = 0xC0DE6401ULL) : rng_(seed) {}

    // Phase E15-B: Tapered De-Shrunk Empirical Bayes fusion
    static inline float tapered_deshrunk_eb(float w_folded, float p_prior, float w_mlp,
                                            uint32_t n, float lc, bool is_large, float kappa) noexcept {
        if (n > 32u || !is_large || kappa <= 0.0f) {
            return w_folded;
        }
        if (n == 0u) {
            return std::clamp(w_mlp, -31.5f, 31.5f);
        }
        const float nf = static_cast<float>(n);
        const float w_deshrunk = ((nf + lc) * w_folded - lc * p_prior + kappa * w_mlp) / (nf + kappa);
        const float taper = (n <= 10u) ? 1.0f : std::clamp(1.0f - static_cast<float>(n - 10u) / 22.0f, 0.0f, 1.0f);
        return (1.0f - taper) * w_folded + taper * std::clamp(w_deshrunk, -31.5f, 31.5f);
    }

    // E19-A: Target-Calibrated Bounded PairRank (strictly C1 convex asymmetric Huber)
    static inline void eval_bounded_pair_loss(float margin, float dy_target, float pw,
                                              float delta, float over_eps,
                                              float& out_loss, float& out_g, float& out_h) noexcept {
        const float d = std::max(0.25f, delta);
        const float diff = margin - dy_target;
        if (diff < 0.0f) {
            const float a = -diff;
            if (a <= d) {
                out_loss = 0.5f * pw * a * a;
                out_g    = pw * diff;
                out_h    = pw;
            } else {
                out_loss = pw * d * (a - 0.5f * d);
                out_g    = -pw * d;
                out_h    = pw * (d / a);
            }
        } else {
            const float w2 = std::max(0.0f, over_eps) * pw;
            if (w2 <= 0.0f) {
                out_loss = 0.0f;
                out_g    = 0.0f;
                out_h    = 1.0e-4f * pw;
            } else if (diff <= d) {
                out_loss = 0.5f * w2 * diff * diff;
                out_g    = w2 * diff;
                out_h    = std::max(w2, 1.0e-4f * pw);
            } else {
                out_loss = w2 * d * (diff - 0.5f * d);
                out_g    = w2 * d;
                out_h    = std::max(w2 * (d / diff), 1.0e-4f * pw);
            }
        }
    }

    // E15-A / E19-A: Continuous w_fin target blend & boosted endgame weight for P2Core
    static inline double compute_p2core_sample_weight_and_target(const Sample32& s, double& out_target,
                                                                 bool continuous_w_fin = true) noexcept {
        const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
        const int st  = EvalT::stage_for_ply(ply);
        const auto bs = detail::band_schedule(st >> 1);

        double w_ply = bs.w_ply;
        if (ply >= 42 && ply <= 53) {
            w_ply = 1.45;
        } else if (ply >= 54) {
            w_ply = 1.25;
        }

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
        if ((s.flags & (S32_IS_FORK | S32_PAIR_SECOND)) != 0u) {
            w_q *= 1.15;
        }

        const double td_d   = q8_to_discs(s.td_anchor_q8);
        const double leaf_d = q8_to_discs(s.leaf_val_q8);
        if (is_exact) {
            out_target = td_d;
        } else if ((s.flags & (S32_IS_LEAF_RESEARCH | S32_OFFPOLICY_TRUNC)) != 0u) {
            out_target = leaf_d;
        } else if (continuous_w_fin) {
            if (ply < 8) {
                out_target = leaf_d;
            } else if (ply < 24) {
                const double w_fin = 0.20 * (static_cast<double>(ply) / 24.0);
                out_target = w_fin * td_d + (1.0 - w_fin) * leaf_d;
            } else if (ply <= 39) {
                const double w_fin = 0.20 + 0.80 * std::pow(static_cast<double>(ply - 24) / 16.0, 1.35);
                out_target = w_fin * td_d + (1.0 - w_fin) * leaf_d;
            } else {
                out_target = td_d;
            }
        } else {
            if (ply < 24) {
                out_target = leaf_d;
            } else if (ply <= 41) {
                const double k0 = 4.0 * (10.0 / std::max(6.0, static_cast<double>(s.depth_eff)));
                const double w_fin = 1.0 / (1.0 + std::pow(static_cast<double>(42 - ply) / k0, 1.25));
                out_target = w_fin * td_d + (1.0 - w_fin) * leaf_d;
            } else {
                out_target = td_d;
            }
        }

        return (static_cast<double>(s.weight_q8) / 256.0) * w_ply * w_q;
    }

    // D4-symmetric 8-cell parent projection indices for every num_cells >= 9 pattern type
    static inline std::array<int, 8> parent_keep_pos(int tid) noexcept {
        if constexpr (EvalT::kPatternVer == 4) {
            if (tid == 2) return {0, 1, 2, 3, 5, 6, 7, 8};          // Corner2x5 -> Corner2x4
            if (tid == 3 || tid == 9) return {0, 1, 2, 4, 5, 6, 7, 8}; // Corner10_tri / Diag7+2Cnr
            return {0, 1, 2, 3, 4, 5, 6, 7};                        // Edge+2X, Corner3x3+Diag, Line2+2C
        } else {
            if (tid == 4 || (EvalT::kPatternVer >= 2 && tid == 15)) {
                return {0, 1, 2, 3, 5, 6, 7, 8}; // Corner2x4 & MidBlock2x4
            }
            if (tid == 5 || (EvalT::kPatternVer >= 3 && tid == 12)) {
                return {0, 1, 2, 4, 5, 6, 7, 8}; // Corner8_no22 / Diag7_8
            }
            if (EvalT::kPatternVer >= 3 && tid == 6) {
                return {1, 2, 3, 4, 5, 6, 7, 8}; // Inner8_no33 from Inner3x3+Corner
            }
            return {0, 1, 2, 3, 4, 5, 6, 7}; // Edge8, CornerCross8/Corner8_no22, Line2/3/4, Diag8
        }
    }

    static inline uint8_t d4_sq_local(uint8_t sq, int sym) noexcept {
        int r = sq >> 3, col = sq & 7;
        if (sym & 1) col = 7 - col;
        if (sym & 2) r   = 7 - r;
        if (sym & 4) std::swap(r, col);
        return static_cast<uint8_t>((r << 3) | col);
    }

    // E15-A: D4-canonical shared 8-cell parent hierarchy map (works for both v1 and v2)
    struct HierParentMap {
        static constexpr uint16_t kNoParent = 0xFFFFu;

        struct ActiveParentPat {
            uint8_t  src_pat_idx;
            uint8_t  parent_type_id;
            uint32_t p_canon_off;
        };

        uint32_t C_c = 0u; // total child canonical states
        uint32_t C_p = 0u; // total shared 8c parent canonical states
        int      num_parent_types = 0;

        std::vector<uint32_t> raw_to_canon;          // [kTotalStates] -> [0..C_c)
        std::vector<uint16_t> raw_to_local_canon;    // [kTotalStates] -> local canon within type
        std::array<uint32_t, kNumTypes>    type_canon_off{};
        std::array<uint32_t, kNumPatterns> pat_canon_off{};
        std::vector<uint8_t>  canon_is_large;        // [C_c] 1 iff num_cells >= 9

        std::vector<uint16_t> child_to_parent;       // [C_c] -> [0..C_p) or kNoParent
        std::vector<uint8_t>  parent_share_deg;      // [C_p] share degree K in {1,2,3}
        std::vector<float>    parent_inv_share;      // [C_p] 1.0f / K
        std::vector<uint32_t> p_child_off;           // [C_p + 1] CSR offsets
        std::vector<uint32_t> p_child_ids;           // [sum_deg] child canon IDs per parent
        std::vector<ActiveParentPat> active_parent_pats; // v2: 28 inst, v1: 20 inst
    };

    static inline HierParentMap build_hier_parent_map() {
        const auto& tbl = EvalT::tables();
        std::array<uint32_t, 11> pow3_arr{};
        pow3_arr[0] = 1u;
        for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;

        HierParentMap hm{};
        hm.raw_to_canon.assign(kTotalStates, 0u);
        hm.raw_to_local_canon.assign(kTotalStates, 0u);
        hm.canon_is_large.reserve(270000u);

        // 1. Build child canonical IDs (identical to Flat PCG)
        uint32_t num_canon = 0u;
        for (int tid = 0; tid < kNumTypes; ++tid) {
            const auto& ts = tbl.types[static_cast<size_t>(tid)];
            const int k = ts.num_cells;
            const uint32_t sc = ts.state_count;
            const uint8_t is_large = (k >= 9) ? 1u : 0u;
            hm.type_canon_off[static_cast<size_t>(tid)] = num_canon;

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
                    hm.canon_is_large.push_back(is_large);
                }
                const uint32_t lid = rep_to_local[cp];
                hm.raw_to_local_canon[ts.w_offset + s] = static_cast<uint16_t>(lid);
                hm.raw_to_canon[ts.w_offset + s]       = num_canon + lid;
            }
            num_canon += local_cnt;
        }
        hm.C_c = num_canon;
        for (int p = 0; p < kNumPatterns; ++p) {
            hm.pat_canon_off[static_cast<size_t>(p)] = hm.type_canon_off[tbl.pats[static_cast<size_t>(p)].type_id];
        }

        // 2. Discover unique D4-canonical shared 8-cell parent types
        struct ParentTypeRec {
            std::array<uint8_t, 8> base_cells{};
            uint8_t  share_deg   = 0u;
            uint8_t  first_tid   = 0u;
            uint32_t p_canon_off = 0u;
            uint32_t p_canon_cnt = 0u;
            std::array<uint16_t, 6561> raw_to_local_pcanon{};
        };
        std::vector<ParentTypeRec> ptypes;
        std::array<int, kNumTypes> type_to_ptid{};
        type_to_ptid.fill(-1);

        uint32_t cur_cp = 0u;
        for (int tid = 0; tid < kNumTypes; ++tid) {
            const auto& ts = tbl.types[static_cast<size_t>(tid)];
            if (ts.num_cells < 9) continue;

            // Find first pattern instance of this tid (the base sym=0 instance)
            int base_pat = -1;
            for (int p = 0; p < kNumPatterns; ++p) {
                if (tbl.pats[static_cast<size_t>(p)].type_id == tid) {
                    base_pat = p;
                    break;
                }
            }
            const auto keep = parent_keep_pos(tid);
            std::array<uint8_t, 8> pcells{};
            for (int i = 0; i < 8; ++i) {
                pcells[static_cast<size_t>(i)] = tbl.pats[static_cast<size_t>(base_pat)].cells[keep[static_cast<size_t>(i)]];
            }

            int found = -1;
            for (int pt = 0; pt < static_cast<int>(ptypes.size()); ++pt) {
                if (ptypes[static_cast<size_t>(pt)].base_cells == pcells) {
                    found = pt;
                    break;
                }
            }
            if (found >= 0) {
                ptypes[static_cast<size_t>(found)].share_deg++;
                type_to_ptid[static_cast<size_t>(tid)] = found;
                continue;
            }

            ParentTypeRec rec{};
            rec.base_cells  = pcells;
            rec.share_deg   = 1u;
            rec.first_tid   = static_cast<uint8_t>(tid);
            rec.p_canon_off = cur_cp;

            uint64_t base_mask = 0ULL;
            for (int i = 0; i < 8; ++i) base_mask |= (1ULL << pcells[static_cast<size_t>(i)]);
            uint8_t stab_perms[8][8]{};
            int num_stab = 0;
            for (int sym = 0; sym < 8; ++sym) {
                uint64_t m = 0ULL;
                uint8_t tr[8]{};
                for (int i = 0; i < 8; ++i) {
                    tr[i] = d4_sq_local(pcells[static_cast<size_t>(i)], sym);
                    m |= (1ULL << tr[i]);
                }
                if (m == base_mask) {
                    for (int i = 0; i < 8; ++i) {
                        for (int j = 0; j < 8; ++j) {
                            if (tr[i] == pcells[static_cast<size_t>(j)]) {
                                stab_perms[num_stab][i] = static_cast<uint8_t>(j);
                                break;
                            }
                        }
                    }
                    ++num_stab;
                }
            }

            constexpr uint32_t kUnassigned = 0xFFFFFFFFu;
            std::array<uint32_t, 6561> rep_to_local{};
            rep_to_local.fill(kUnassigned);
            uint32_t lcnt = 0u;
            uint8_t dig[8]{};
            for (uint32_t s = 0u; s < 6561u; ++s) {
                uint32_t tmp = s;
                for (int i = 0; i < 8; ++i) { dig[i] = static_cast<uint8_t>(tmp % 3u); tmp /= 3u; }
                uint32_t canon = s;
                for (int si = 1; si < num_stab; ++si) {
                    uint32_t ps = 0u;
                    for (int i = 0; i < 8; ++i) ps += static_cast<uint32_t>(dig[stab_perms[si][i]]) * pow3_arr[i];
                    if (ps < canon) canon = ps;
                }
                if (rep_to_local[canon] == kUnassigned) {
                    rep_to_local[canon] = lcnt++;
                }
                rec.raw_to_local_pcanon[s] = static_cast<uint16_t>(rep_to_local[canon]);
            }
            rec.p_canon_cnt = lcnt;
            cur_cp += lcnt;

            const int pt_id = static_cast<int>(ptypes.size());
            type_to_ptid[static_cast<size_t>(tid)] = pt_id;
            ptypes.push_back(rec);
        }

        hm.C_p = cur_cp;
        hm.num_parent_types = static_cast<int>(ptypes.size());
        hm.parent_share_deg.assign(hm.C_p, 1u);
        hm.parent_inv_share.assign(hm.C_p, 1.0f);
        for (int pt = 0; pt < hm.num_parent_types; ++pt) {
            const auto& rec = ptypes[static_cast<size_t>(pt)];
            const float inv_k = 1.0f / static_cast<float>(rec.share_deg);
            for (uint32_t j = 0u; j < rec.p_canon_cnt; ++j) {
                hm.parent_share_deg[rec.p_canon_off + j] = rec.share_deg;
                hm.parent_inv_share[rec.p_canon_off + j] = inv_k;
            }
            for (int p = 0; p < kNumPatterns; ++p) {
                if (tbl.pats[static_cast<size_t>(p)].type_id == rec.first_tid) {
                    hm.active_parent_pats.push_back(typename HierParentMap::ActiveParentPat{
                        static_cast<uint8_t>(p), static_cast<uint8_t>(pt), rec.p_canon_off
                    });
                }
            }
        }

        // 3. Map every child canonical ID -> shared parent canonical ID + CSR parent->children
        hm.child_to_parent.assign(hm.C_c, HierParentMap::kNoParent);
        for (int tid = 0; tid < kNumTypes; ++tid) {
            const int pt = type_to_ptid[static_cast<size_t>(tid)];
            if (pt < 0) continue;
            const auto& ts  = tbl.types[static_cast<size_t>(tid)];
            const auto& rec = ptypes[static_cast<size_t>(pt)];
            const auto keep = parent_keep_pos(tid);
            uint8_t digs[10]{};
            for (uint32_t s = 0u; s < ts.state_count; ++s) {
                const uint32_t cid = hm.raw_to_canon[ts.w_offset + s];
                if (hm.child_to_parent[cid] != HierParentMap::kNoParent) continue;
                uint32_t tmp = s;
                for (int i = 0; i < ts.num_cells; ++i) { digs[i] = static_cast<uint8_t>(tmp % 3u); tmp /= 3u; }
                uint32_t ps = 0u;
                for (int i = 0; i < 8; ++i) ps += static_cast<uint32_t>(digs[keep[static_cast<size_t>(i)]]) * pow3_arr[i];
                const uint32_t pid = rec.p_canon_off + rec.raw_to_local_pcanon[ps];
                hm.child_to_parent[cid] = static_cast<uint16_t>(pid);
            }
        }

        hm.p_child_off.assign(hm.C_p + 1u, 0u);
        for (uint32_t c = 0u; c < hm.C_c; ++c) {
            const uint16_t pid = hm.child_to_parent[c];
            if (pid != HierParentMap::kNoParent) {
                hm.p_child_off[static_cast<size_t>(pid) + 1u]++;
            }
        }
        for (uint32_t p = 0u; p < hm.C_p; ++p) {
            hm.p_child_off[static_cast<size_t>(p) + 1u] += hm.p_child_off[static_cast<size_t>(p)];
        }
        hm.p_child_ids.assign(hm.p_child_off[hm.C_p], 0u);
        std::vector<uint32_t> cur = hm.p_child_off;
        for (uint32_t c = 0u; c < hm.C_c; ++c) {
            const uint16_t pid = hm.child_to_parent[c];
            if (pid != HierParentMap::kNoParent) {
                hm.p_child_ids[cur[pid]++] = c;
            }
        }
        return hm;
    }


    struct ParentMap {
        uint32_t total_parent_states = 0;
        std::array<uint32_t, kNumTypes> type_p_off{};
        std::array<uint32_t, kNumTypes> type_p_cnt{};
        std::array<uint8_t,  kNumTypes> type_has_p{};
        std::array<std::vector<uint16_t>, kNumTypes> proj;
        std::array<uint32_t, kNumPatterns> pat_p_off{};
        std::array<uint8_t,  kNumPatterns> pat_has_p{};
        std::array<uint8_t,  kNumPatterns> pat_tid{};
    };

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

            std::array<float, kParityStates>     parity{};
            std::array<float, kParityStates>     parity_m{};
            std::array<float, kParityStates>     parity_v{};
            std::array<uint32_t, kParityStates>  parity_step{};

            std::array<float, kPotMobStates>     potmob{};
            std::array<float, kPotMobStates>     potmob_m{};
            std::array<float, kPotMobStates>     potmob_v{};
            std::array<uint32_t, kPotMobStates>  potmob_step{};

            std::array<float, kEdgeStabStates>   estab{};
            std::array<float, kEdgeStabStates>   estab_m{};
            std::array<float, kEdgeStabStates>   estab_v{};
            std::array<uint32_t, kEdgeStabStates> estab_step{};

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

            float qb_w[kQuadBilinearDim]{};
            bool  qb_enabled = false;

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


        struct ResidualLevel {
            std::vector<float> w, w_m, w_v;
            std::vector<uint32_t> w_step;
            std::vector<float> pw, pw_m, pw_v;
            std::vector<uint32_t> pw_step;
            std::array<float, kSurplusStates>    surplus{};
            std::array<float, kSurplusStates>    surplus_m{};
            std::array<float, kSurplusStates>    surplus_v{};
            std::array<uint32_t, kSurplusStates> surplus_step{};
            std::array<float, kParityStates>     parity{};
            std::array<float, kParityStates>     parity_m{};
            std::array<float, kParityStates>     parity_v{};
            std::array<uint32_t, kParityStates>  parity_step{};
            std::array<float, kPotMobStates>     potmob{};
            std::array<float, kPotMobStates>     potmob_m{};
            std::array<float, kPotMobStates>     potmob_v{};
            std::array<uint32_t, kPotMobStates>  potmob_step{};
            std::array<float, kEdgeStabStates>   estab{};
            std::array<float, kEdgeStabStates>   estab_m{};
            std::array<float, kEdgeStabStates>   estab_v{};
            std::array<uint32_t, kEdgeStabStates> estab_step{};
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


    struct ValSampleCache {
        uint16_t eff[kNumPatterns];
        double   target;
        uint8_t  ply;
        uint8_t  stage;
        uint8_t  dp;
        uint8_t  do_c;
        uint8_t  pmask;
        uint8_t  pot_i;
        uint8_t  stab_i;
        uint8_t  is_close;
        uint8_t  my_mob = 0u;
        uint8_t  opp_mob = 0u;
    };

    struct ValPairCache {
        uint16_t e1[kNumPatterns];
        uint16_t e2[kNumPatterns];
        uint8_t  stage;
        uint8_t  dp1, do1, pm1, po1, es1;
        uint8_t  dp2, do2, pm2, po2, es2;
        int8_t   sg1, sg2;
        int8_t   cmp;
    };

    struct EnsTarget4 {
        int16_t  mean_q8 = 0;
        uint16_t std_q8  = 0xFFFFu; // 0xFFFF = invalid / skipped (ply >= distill_max_ply)
    };
    static_assert(sizeof(EnsTarget4) == 4, "EnsTarget4 must be 4 bytes");

    static inline void adamw_update_lut(float& param, float& m, float& v, uint32_t& step_cnt,
                                        float grad, float lr, float wd, float clamp_abs) noexcept {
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
        ++step_cnt;
        m = kBeta1 * m + (1.0f - kBeta1) * grad;
        v = kBeta2 * v + (1.0f - kBeta2) * grad * grad;
        const float inv_bc1 = (step_cnt < 256u)  ? inv_bc1_lut[step_cnt]  : 1.0f;
        const float inv_bc2 = (step_cnt < 4096u) ? inv_bc2_lut[step_cnt] : 1.0f;
        const float mhat = m * inv_bc1;
        const float vhat = v * inv_bc2;
        param = std::clamp(param * (1.0f - lr * wd) - lr * mhat / (std::sqrt(vhat) + kEps), -clamp_abs, clamp_abs);
    }

    struct TrainCtx {
        TrainCtx(const MmapRingBufferV2& r,
                 const MmapRingBufferV2* er,
                 const MmapRingBufferV2* dr,
                 const MmapRingBufferV2* er2,
                 const MmapRingBufferV2* er3,
                 const MmapRingBufferV2* er4)
            : ring(r), extra_ring(er), dag_ring(dr), extra_ring2(er2), extra_ring3(er3), extra_ring4(er4) {}
        const MmapRingBufferV2& ring;
        const MmapRingBufferV2* extra_ring = nullptr;
        const MmapRingBufferV2* dag_ring = nullptr;
        const MmapRingBufferV2* extra_ring2 = nullptr;
        const MmapRingBufferV2* extra_ring3 = nullptr;
        const MmapRingBufferV2* extra_ring4 = nullptr;

        std::chrono::steady_clock::time_point t0;
        P2CorePipelineReport rep{};
        P2CoreTrainConfig cfg{};

        uint64_t N1 = 0, N2 = 0, start2 = 0, N2_eff = 0, N12 = 0;
        uint64_t N2b = 0, start2b = 0, N2b_eff = 0, N123 = 0;
        uint64_t N2c = 0, start2c = 0, N2c_eff = 0, N1234 = 0;
        uint64_t N2d = 0, start2d = 0, N2d_eff = 0, N12345 = 0;
        uint64_t N3 = 0, total_n = 0;
        uint64_t recent_start = 0;

        ParentMap pmap{};
        std::vector<uint64_t> train_idx;
        std::vector<uint64_t> recent_idx;
        std::vector<uint64_t> old_idx;
        std::vector<uint64_t> val_idx;
        std::vector<uint64_t> train_pairs;
        std::vector<uint64_t> val_pairs;

        int  n_stages = 0;
        bool is_60 = false;
        uint32_t P_STATES = 0;
        int  n_threads = 1;

        std::vector<StageFP32> stages;
        ResidualLevel glob_lvl{0u, false};
        std::vector<ResidualLevel> c6_lvls;
        std::vector<ResidualLevel> mid22_lvls;
        bool hier_folded = false;

        std::unique_ptr<detail::LocalTrainerPool> trainer_pool;
        std::unique_ptr<HierParentMap> lifted_hmap;
        std::vector<ValSampleCache> val_cache;
        std::vector<ValPairCache>   val_pair_cache;
        std::vector<EnsTarget4>     ens_cache;
        std::vector<double>         p1_st_mae;

        std::unique_ptr<typename EvalT::FoldedFmTable>     built_fm16;
        std::unique_ptr<typename EvalT::DualScreluTable>   built_ds;
        std::unique_ptr<typename EvalT::DualScreluTable32> built_ds32;
        std::unique_ptr<typename EvalT::HybridV5Table>     built_v5;
        bool has_built_fm = false;
        bool has_built_ds = false;
        bool has_built_v5 = false;
        bool has_built_nl = false;

        const Sample32& at_merged(uint64_t gidx) const {
            if (gidx < N1)     return ring.at_logical(gidx);
            if (gidx < N12)    return extra_ring->at_logical(start2 + (gidx - N1));
            if (gidx < N123)   return extra_ring2->at_logical(start2b + (gidx - N12));
            if (gidx < N1234)  return extra_ring3->at_logical(start2c + (gidx - N123));
            if (gidx < N12345) return extra_ring4->at_logical(start2d + (gidx - N1234));
            return dag_ring->at_logical(gidx - N12345);
        }
        Ownership16 ownership_at_merged(uint64_t gidx) const noexcept {
            if (gidx < N1)     return ring.ownership_at_logical(gidx);
            if (gidx < N12)    return extra_ring->ownership_at_logical(start2 + (gidx - N1));
            if (gidx < N123)   return extra_ring2->ownership_at_logical(start2b + (gidx - N12));
            if (gidx < N1234)  return extra_ring3->ownership_at_logical(start2c + (gidx - N123));
            if (gidx < N12345) return extra_ring4->ownership_at_logical(start2d + (gidx - N1234));
            return dag_ring->ownership_at_logical(gidx - N12345);
        }
        bool is_extra_idx(uint64_t gidx)  const noexcept { return gidx >= N1 && gidx < N12; }
        bool is_extra2_idx(uint64_t gidx) const noexcept { return gidx >= N12 && gidx < N123; }
        bool is_extra3_idx(uint64_t gidx) const noexcept { return gidx >= N123 && gidx < N1234; }
        bool is_extra4_idx(uint64_t gidx) const noexcept { return gidx >= N1234 && gidx < N12345; }
        bool is_dag_idx(uint64_t gidx)    const noexcept { return gidx >= N12345; }

        int stage_of(int ply) const noexcept {
            return is_60 ? std::clamp(ply, 0, 59) : EvalT::stage_for_ply(ply);
        }
        int mid22_of(int st_id) const noexcept {
            return is_60 ? EvalT::stage_for_ply(st_id) : st_id;
        }
        int coarse_of_st(int st_id) const noexcept {
            return detail::coarse_of(is_60 ? EvalT::stage_for_ply(st_id) : st_id);
        }
        float loss_grad_scalar(int st_id, float pred, float target) const noexcept {
            if (!cfg.use_wdl_loss) {
                const float diff = pred - target;
                const float d_hub = (std::abs(diff) <= cfg.huber_delta)
                    ? diff : (diff > 0.0f ? cfg.huber_delta : -cfg.huber_delta);
                if (cfg.wdl_power_alpha <= 0.0f) return d_hub;
                const int ply_est = (n_stages == EvalT::kMaxStages) ? st_id : ((st_id * 60) / std::max(1, n_stages));
                const float tau = (ply_est >= 40) ? 3.5f : 5.0f;
                const float a_p = std::clamp((ply_est >= 40) ? (0.40f * cfg.wdl_power_alpha) : cfg.wdl_power_alpha, 0.0f, 0.85f);
                const float av  = std::clamp(pred / tau, -16.0f, 16.0f);
                const float bv  = std::clamp(target / tau, -16.0f, 16.0f);
                const float pv  = 1.0f / (1.0f + std::exp(-av));
                const float py  = 1.0f / (1.0f + std::exp(-bv));
                const float e   = pv - py;
                const float d_p25 = 10.0f * tau * ((e >= 0.0f) ? 1.0f : -1.0f)
                                  * std::pow(std::abs(e), 1.5f) * pv * (1.0f - pv);
                return (1.0f - a_p) * d_hub + a_p * d_p25;
            }
            const auto bs = detail::band_schedule(mid22_of(st_id) >> 1);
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
        }
        bool ds_uses_exact_mob() const noexcept {
            return (built_ds && built_ds->use_exact_mob != 0u) ||
                   (built_ds32 && built_ds32->use_exact_mob != 0u) ||
                   (built_v5 && built_v5->use_exact_mob != 0u);
        }
        bool filter_and_weight_sample(uint64_t idx, const Sample32& s, double& target_d, double& wt,
                                      double* out_hard_target = nullptr) const noexcept {
            const uint64_t tail_start = (cfg.tail_window > 0ULL && N1 > cfg.tail_window)
                ? (N1 - cfg.tail_window) : 0ULL;
            const bool is_old = (cfg.tail_window > 0ULL && idx < N1 && idx < tail_start);
            if (is_old && cfg.old_weight <= 0.0f) return false;
            const bool is_d4_leaf = ((s.flags & S32_IS_LEAF_RESEARCH) != 0u);
            if (is_d4_leaf && (cfg.skip_d4_leaves || (cfg.use_pcg && cfg.d4_leaf_weight <= 0.0f))) return false;

            wt = compute_p2core_sample_weight_and_target(s, target_d, cfg.continuous_w_fin);
            const double hard_target = target_d;
            if (out_hard_target != nullptr) *out_hard_target = hard_target;
            if (cfg.adamw_close_weight && !cfg.use_pcg &&
                static_cast<int>(s.ply) < cfg.close_weight_max_ply) {
                const double ys = hard_target / 15.0;
                const double fl = std::clamp(static_cast<double>(cfg.close_weight_floor), 0.05, 1.0);
                wt *= std::max(fl, 1.0 / (1.0 + ys * ys));
            }
            if (!ens_cache.empty() && cfg.distill_alpha > 0.0f &&
                static_cast<int>(s.ply) < cfg.distill_max_ply &&
                !(cfg.extra4_skip_distill && is_extra4_idx(idx))) {
                const auto et = ens_cache[static_cast<size_t>(idx)];
                if (et.std_q8 != 0xFFFFu) {
                    const double ens_mu = static_cast<double>(et.mean_q8) / 256.0;
                    const double ens_sd = static_cast<double>(et.std_q8) / 256.0;
                    double gate = 1.0;
                    if (cfg.distill_tau_u > 0.0f) {
                        const double r = ens_sd / static_cast<double>(cfg.distill_tau_u);
                        gate = std::exp(-0.5 * r * r);
                    }
                    const double akd = std::clamp(static_cast<double>(cfg.distill_alpha) * gate, 0.0, 0.95);
                    target_d = (1.0 - akd) * hard_target + akd * ens_mu;
                }
            }
            if (is_d4_leaf && cfg.use_pcg) {
                wt *= static_cast<double>(cfg.d4_leaf_weight);
            }
            if (is_extra_idx(idx)) {
                wt *= static_cast<double>(cfg.extra_weight);
            } else if (is_extra2_idx(idx)) {
                wt *= static_cast<double>(cfg.extra2_weight);
            } else if (is_extra3_idx(idx)) {
                wt *= static_cast<double>(cfg.extra3_weight);
            } else if (is_extra4_idx(idx)) {
                wt *= static_cast<double>(cfg.extra4_weight);
            } else if (is_dag_idx(idx)) {
                wt *= static_cast<double>(cfg.dag_weight);
            }
            if (is_old) {
                wt *= static_cast<double>(cfg.old_weight);
            }
            const int bk = sample_ts_bound_kind(s);
            if (cfg.use_pcg && (bk == 1 || bk == -1)) return false;
            if (s.ply >= 42) {
                wt *= static_cast<double>(cfg.eg_weight_scale);
            }
            if (bk != 0) {
                wt *= static_cast<double>(cfg.treestrap_weight);
            }
            return wt > 0.0;
        }
        void build_epoch_order(std::vector<uint64_t>& out_order, std::mt19937_64& rng) {
            if (cfg.recent_ratio > 0.0f && !recent_idx.empty() && !old_idx.empty()) {
                std::shuffle(recent_idx.begin(), recent_idx.end(), rng);
                std::shuffle(old_idx.begin(), old_idx.end(), rng);
                const size_t tot = train_idx.size();
                const size_t n_rec = std::clamp<size_t>(
                    static_cast<size_t>(std::llround(static_cast<double>(cfg.recent_ratio) * static_cast<double>(tot))),
                    1u, tot - 1u);
                const size_t n_old = tot - n_rec;
                out_order.resize(tot);
                for (size_t k = 0; k < n_rec; ++k) out_order[k] = recent_idx[k % recent_idx.size()];
                for (size_t k = 0; k < n_old; ++k) out_order[n_rec + k] = old_idx[k % old_idx.size()];
                std::shuffle(out_order.begin(), out_order.end(), rng);
            } else {
                out_order = train_idx;
                std::shuffle(out_order.begin(), out_order.end(), rng);
            }
        }
        int32_t eval_built_fm_q3(int st_id, const uint16_t eff[kNumPatterns],
                                 uint8_t dp, uint8_t par_i, uint8_t pot_i, uint8_t est_i,
                                 uint8_t my_mob = 0u, uint8_t opp_mob = 0u,
                                 const typename EvalT::StageTableV3* qtab = nullptr) const noexcept {
            if constexpr (EvalT::kPatternVer >= 3) {
                if (built_v5 && qtab != nullptr) {
                    return EvalT::eval_v5_hybrid_q3_from_eff(*built_v5, *qtab, st_id, eff, dp, par_i, pot_i, est_i, my_mob, opp_mob);
                }
                if (built_ds32) return EvalT::eval_dual_screlu_q3_from_eff(*built_ds32, st_id, eff, dp, par_i, pot_i, est_i, my_mob, opp_mob);
                if (built_ds)   return EvalT::eval_dual_screlu_q3_from_eff(*built_ds,   st_id, eff, dp, par_i, pot_i, est_i, my_mob, opp_mob);
                if (built_fm16) return EvalT::eval_folded_fm_q3_from_eff(*built_fm16, st_id, eff, dp, par_i, pot_i, est_i);
            } else {
                (void)st_id; (void)eff; (void)dp; (void)par_i; (void)pot_i; (void)est_i; (void)my_mob; (void)opp_mob; (void)qtab;
            }
            return 0;
        }
        float forward_hpf_linear(int st_id, const uint16_t eff[kNumPatterns],
                                 float g_out[kNumGroups], int disc_p = 0,
                                 uint8_t par_idx = 0u, uint8_t pot_idx = 32u,
                                 uint8_t stab_idx = 16u) const noexcept {
            const auto& tbl = EvalT::tables();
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
            if constexpr (kHasGlobalFeats) {
                const size_t pi = static_cast<size_t>(kParityCanon[par_idx & 15u]);
                const size_t po = static_cast<size_t>(std::min<int>(pot_idx, kPotMobStates - 1));
                const size_t es = static_cast<size_t>(std::min<int>(stab_idx, kEdgeStabStates - 1));
                float gv = st.parity[pi] + st.potmob[po] + st.estab[es];
                if (!hier_folded) {
                    gv += glob_lvl.parity[pi] + c6_lvls[static_cast<size_t>(c6)].parity[pi]
                        + glob_lvl.potmob[po] + c6_lvls[static_cast<size_t>(c6)].potmob[po]
                        + glob_lvl.estab[es]  + c6_lvls[static_cast<size_t>(c6)].estab[es];
                    if (is_60) {
                        const auto& ml = mid22_lvls[static_cast<size_t>(m22)];
                        gv += ml.parity[pi] + ml.potmob[po] + ml.estab[es];
                    }
                }
                sum += gv;
            } else {
                (void)par_idx; (void)pot_idx; (void)stab_idx;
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
        }
    };
