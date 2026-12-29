    struct WeightsDef {
        HugePageBuffer<StageTable> stages;
        HugePageBuffer<VarStageTable> var_stages;
        HugePageBuffer<FoldedFmTable> fm_table;
        HugePageBuffer<FoldedFmTable8> fm_table8;
        HugePageBuffer<FoldedFmV2Head> fm_v2_head;
        HugePageBuffer<FoldedFmV2Head8> fm_v2_head8;
        HugePageBuffer<DualScreluTable> ds_table;
        HugePageBuffer<DualScreluTable32> ds_table32;
        HugePageBuffer<DualScreluL2Head> ds_l2_head;
        HugePageBuffer<DualScreluPatExt32> ds_pat_ext32;
        struct CopyableAtomicU8 {
            std::atomic<uint8_t> val{0u};
            CopyableAtomicU8() noexcept = default;
            CopyableAtomicU8(const CopyableAtomicU8& o) noexcept
                : val(o.val.load(std::memory_order_relaxed)) {}
            CopyableAtomicU8& operator=(const CopyableAtomicU8& o) noexcept {
                val.store(o.val.load(std::memory_order_relaxed), std::memory_order_relaxed);
                return *this;
            }
            CopyableAtomicU8(CopyableAtomicU8&& o) noexcept
                : val(o.val.load(std::memory_order_relaxed)) {}
            CopyableAtomicU8& operator=(CopyableAtomicU8&& o) noexcept {
                val.store(o.val.load(std::memory_order_relaxed), std::memory_order_relaxed);
                return *this;
            }
        };
        mutable HugePageBuffer<CanonStageTableV3> canon_stages;
        mutable CopyableAtomicU8 canon_pending_{};
        mutable std::shared_ptr<const RuntimeV3Data> rt_v3_cache_;

        std::shared_ptr<const RuntimeV3Data> ensure_runtime_v3() const {
#if defined(__ARM_NEON) || defined(__aarch64__)
            if constexpr (PatternVer != 3) {
                return nullptr;
            } else {
                static std::mutex rt_mu;
                std::lock_guard<std::mutex> lk(rt_mu);
                if (rt_v3_cache_) return rt_v3_cache_;
                if (!has_dual_screlu32() || ds_pat_ext_ptr() != nullptr ||
                    ds_l2_ptr() != nullptr || ds_table32[0].use_exact_mob != 0u) {
                    return nullptr;
                }
                const PatternTables& orig_tbl = kTables;
                auto rt = std::make_shared<RuntimeV3Data>();
                rt->tbl = orig_tbl;
                rt->tbl.sq_count.fill(0u);
                rt->tbl.sq_updates = {};
                rt->tbl.delta_pow3 = {};
                rt->tbl.delta_pow3_x2 = {};

                // Build per-type D4-symmetric center-first digit permutation: perm[tid][new_d] = orig_i
                uint8_t perm[kNumTypes][10]{};
                uint8_t pi8[5][8]{};
                for (int tid = 0; tid < kNumTypes; ++tid) {
                    const auto& ps = orig_tbl.pats[static_cast<size_t>([&]() {
                        for (int p = 0; p < kNumPatterns; ++p)
                            if (orig_tbl.pats[static_cast<size_t>(p)].type_id == tid) return p;
                        return 0;
                    }())];
                    const int k = ps.num_cells;
                    auto sort_range = [&](uint8_t* dst, int start, int len) {
                        for (int i = 0; i < len; ++i) dst[i] = static_cast<uint8_t>(start + i);
                        std::stable_sort(dst, dst + len, [&](uint8_t a, uint8_t b) {
                            const int ha = orbit_heat(ps.cells[a]);
                            const int hb = orbit_heat(ps.cells[b]);
                            return ha < hb;
                        });
                    };
                    if (tid == 0 || tid == 3) {
                        // Extra 2 cells at low digits {0,1}; 8 ds32 cells at high digits {2..9} -> exact /9 via *58255>>19
                        sort_range(perm[tid], 8, 2);
                        sort_range(perm[tid] + 2, 0, 8);
                        const int ft = (tid == 0) ? 0 : 1;
                        for (int j = 0; j < 8; ++j) pi8[ft][j] = perm[tid][2 + j];
                    } else if (tid == 7 || tid == 10 || tid == 11) {
                        // 8 ds32 cells at low digits {0..7}; extra 2 cells (if any) at high digits {8,9} -> %6561
                        sort_range(perm[tid], 0, 8);
                        if (k == 10) sort_range(perm[tid] + 8, 8, 2);
                        const int ft = (tid == 7) ? 2 : ((tid == 10) ? 3 : 4);
                        for (int j = 0; j < 8; ++j) pi8[ft][j] = perm[tid][j];
                    } else {
                        sort_range(perm[tid], 0, k);
                    }
                }

                uint32_t pow3_arr[11];
                pow3_arr[0] = 1u;
                for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;

                // Rebuild rt->tbl delta/update tables with permuted cell weights
                for (int p = 0; p < kNumPatterns; ++p) {
                    const auto& ps = orig_tbl.pats[static_cast<size_t>(p)];
                    const int tid = ps.type_id;
                    const int k = ps.num_cells;
                    uint16_t cell_w[10]{};
                    for (int new_d = 0; new_d < k; ++new_d) {
                        cell_w[perm[tid][new_d]] = static_cast<uint16_t>(pow3_arr[new_d]);
                    }
                    for (int i = 0; i < k; ++i) {
                        const uint8_t sq = ps.cells[i];
                        const uint8_t cidx = rt->tbl.sq_count[sq]++;
                        rt->tbl.sq_updates[sq][cidx] = SqPatUpdate{cell_w[i], static_cast<uint8_t>(p)};
                        rt->tbl.delta_pow3[sq][static_cast<size_t>(p)] = cell_w[i];
                        rt->tbl.delta_pow3_x2[sq][static_cast<size_t>(p)] = static_cast<uint16_t>(cell_w[i] << 1);
                    }
                }

                // Precompute s_orig -> s_rt map per type
                std::vector<uint16_t> map_rt[kNumTypes];
                for (int tid = 0; tid < kNumTypes; ++tid) {
                    const auto& ti = orig_tbl.types[static_cast<size_t>(tid)];
                    const int k = ti.num_cells;
                    const uint32_t sc = ti.state_count;
                    map_rt[tid].resize(sc);
                    uint8_t d[10]{};
                    for (uint32_t s = 0; s < sc; ++s) {
                        uint32_t tmp = s;
                        for (int i = 0; i < k; ++i) { d[i] = static_cast<uint8_t>(tmp % 3u); tmp /= 3u; }
                        uint32_t ns = 0u;
                        for (int new_d = 0; new_d < k; ++new_d) ns += static_cast<uint32_t>(d[perm[tid][new_d]]) * pow3_arr[new_d];
                        map_rt[tid][s] = static_cast<uint16_t>(ns);
                    }
                }

                // Permute StageTableV3 & VarStageTable
                const int n_st = num_stages();
                rt->stages.assign(static_cast<size_t>(n_st), StageTable{});
                rt->var_stages.assign(static_cast<size_t>(n_st), VarStageTable{});
                for (int st = 0; st < n_st; ++st) {
                    const auto& src = stages[static_cast<size_t>(st)];
                    auto& dst = rt->stages[static_cast<size_t>(st)];
                    dst.linear_bias   = src.linear_bias;
                    dst.stage_shift_a = src.stage_shift_a;
                    dst.stage_shift_b = src.stage_shift_b;
                    dst.stage_shift_c = src.stage_shift_c;
                    dst.qb_enabled    = src.qb_enabled;
                    std::memcpy(dst.surplus, src.surplus, sizeof(dst.surplus));
                    std::memcpy(dst.parity_lut, src.parity_lut, sizeof(dst.parity_lut));
                    std::memcpy(dst.potmob_diff, src.potmob_diff, sizeof(dst.potmob_diff));
                    std::memcpy(dst.edge_stab_diff, src.edge_stab_diff, sizeof(dst.edge_stab_diff));
                    std::memcpy(dst.qb_w, src.qb_w, sizeof(dst.qb_w));
                    const uint8_t* sv = var_stages[static_cast<size_t>(st)].var;
                    uint8_t* dv = rt->var_stages[static_cast<size_t>(st)].var;
                    for (int tid = 0; tid < kNumTypes; ++tid) {
                        const auto& ti = orig_tbl.types[static_cast<size_t>(tid)];
                        const uint32_t sc = ti.state_count;
                        const auto& mp = map_rt[tid];
                        if (v3_is_i16_type(tid)) {
                            const int16_t* sw = src.w_i16 + kV3I16Off[static_cast<size_t>(tid)];
                            int16_t* dw = dst.w_i16 + kV3I16Off[static_cast<size_t>(tid)];
                            for (uint32_t s = 0; s < sc; ++s) dw[mp[s]] = sw[s];
                        } else {
                            const int8_t* sw = src.w_i8 + kV3I8Off[static_cast<size_t>(tid)];
                            int8_t* dw = dst.w_i8 + kV3I8Off[static_cast<size_t>(tid)];
                            for (uint32_t s = 0; s < sc; ++s) dw[mp[s]] = sw[s];
                        }
                        if (ti.has_var) {
                            const uint8_t* svt = sv + ti.var_offset;
                            uint8_t* dvt = dv + ti.var_offset;
                            for (uint32_t s = 0; s < sc; ++s) dvt[mp[s]] = svt[s];
                        }
                    }
                }

                // Permute DualScreluTable32 v_pat[0..4]
                rt->ds32.assign(1u, DualScreluTable32{});
                std::memcpy(&rt->ds32[0], &ds_table32[0], sizeof(DualScreluTable32));
                for (int ft = 0; ft < kFmNumTypes; ++ft) {
                    uint8_t d[8]{};
                    for (uint32_t s = 0; s < static_cast<uint32_t>(kFmStatesPerType); ++s) {
                        uint32_t tmp = s;
                        for (int i = 0; i < 8; ++i) { d[i] = static_cast<uint8_t>(tmp % 3u); tmp /= 3u; }
                        uint32_t ns = 0u;
                        for (int j = 0; j < 8; ++j) ns += static_cast<uint32_t>(d[pi8[ft][j]]) * pow3_arr[j];
                        std::memcpy(rt->ds32[0].v_pat[ft][ns], ds_table32[0].v_pat[ft][s], 32u);
                    }
                }
                rt_v3_cache_ = rt;
                return rt_v3_cache_;
            }
#else
            return nullptr;
#endif
        }

        explicit WeightsDef(int n_stages = kDefaultStages) {
            const int ns = (n_stages == kMaxStages) ? kMaxStages : kDefaultStages;
            stages.assign(static_cast<size_t>(ns), StageTable{});
            if constexpr (PatternVer >= 2) {
                var_stages.assign(static_cast<size_t>(ns), VarStageTable{});
            }
        }

        int num_stages() const noexcept {
            return static_cast<int>(stages.size());
        }

        bool has_folded_fm16() const noexcept {
            return PatternVer >= 3 && !fm_table.empty() && fm_table[0].enabled != 0u;
        }

        bool has_dual_screlu16() const noexcept {
            return PatternVer >= 3 && !ds_table.empty() && ds_table[0].enabled != 0u;
        }

        bool has_dual_screlu32() const noexcept {
            return PatternVer >= 3 && !ds_table32.empty() && ds_table32[0].enabled != 0u;
        }

        bool has_dual_screlu() const noexcept {
            return has_dual_screlu16() || has_dual_screlu32();
        }

        bool has_dual_screlu_l2() const noexcept {
            return has_dual_screlu32() && !ds_l2_head.empty() && ds_l2_head[0].enabled != 0u;
        }

        bool has_dual_screlu_pat8() const noexcept {
            return PatternVer == 3 && has_dual_screlu32() && !ds_pat_ext32.empty() && ds_pat_ext32[0].enabled != 0u;
        }

        const DualScreluL2Head* ds_l2_ptr() const noexcept {
            return has_dual_screlu_l2() ? ds_l2_head.data() : nullptr;
        }

        const DualScreluPatExt32* ds_pat_ext_ptr() const noexcept {
            return has_dual_screlu_pat8() ? ds_pat_ext32.data() : nullptr;
        }

        bool has_canon_v3() const noexcept {
            if constexpr (PatternVer != 3) return false;
            if (canon_pending_.val.load(std::memory_order_acquire) != 0u) {
                static std::mutex canon_mu;
                std::lock_guard<std::mutex> lk(canon_mu);
                if (canon_pending_.val.load(std::memory_order_relaxed) != 0u) {
                    try {
                        (void)build_canon_v3_impl();
                    } catch (...) {
                        canon_stages.clear();
                    }
                    canon_pending_.val.store(0u, std::memory_order_release);
                }
            }
            return canon_stages.size() == stages.size() && !canon_stages.empty();
        }

        bool build_canon_v3() {
            canon_pending_.val.store(0u, std::memory_order_release);
            return build_canon_v3_impl();
        }

        bool build_canon_v3_impl() const {
            if constexpr (PatternVer != 3) {
                canon_stages.clear();
                return false;
            } else {
                const int n_stages = num_stages();
                if (n_stages <= 0) {
                    canon_stages.clear();
                    return false;
                }
                // Reflection swap pairs & canonical class per 10-cell int8 type
                // cls: 1=LR5, 2=F4LR3, 3=F2LR4, 0=RAW(T4)
                static constexpr int kTypeCls[16] = {
                    1, 1, 2, 2, 0, 3, 2, 1, 1, 1, 1, -1, -1, -1, 1, 1
                };
                struct CanonPair {
                    uint16_t s;
                    uint16_t r;
                    uint16_t cidx;
                };
                struct CanonSelf {
                    uint16_t s;
                    uint16_t cidx;
                };
                struct CanonMapPairs {
                    std::vector<CanonPair> pairs;
                    std::vector<CanonSelf> selfs;
                };
                struct CanonV3Tables {
                    CanonMapPairs m_lr5;
                    CanonMapPairs m_t15;
                    CanonMapPairs m_t2;
                    CanonMapPairs m_t3;
                    CanonMapPairs m_t6;
                    CanonMapPairs m_t5;
                };
                static const CanonV3Tables ct = []() {
                    static constexpr uint32_t kPow3[11] = {
                        1u, 3u, 9u, 27u, 81u, 243u, 729u, 2187u, 6561u, 19683u, 59049u
                    };
                    static constexpr int kLr5L[5]    = {0, 1, 2, 3, 8};
                    static constexpr int kLr5R[5]    = {7, 6, 5, 4, 9};
                    static constexpr int kT15L[5]    = {0, 1, 4, 5, 6};
                    static constexpr int kT15R[5]    = {3, 2, 9, 8, 7};
                    static constexpr int kT2F[4]     = {0, 1, 2, 3};
                    static constexpr int kT2L[3]     = {4, 6, 8};
                    static constexpr int kT2R[3]     = {5, 7, 9};
                    static constexpr int kT3F[4]     = {0, 4, 8, 9};
                    static constexpr int kT3L[3]     = {1, 2, 5};
                    static constexpr int kT3R[3]     = {3, 6, 7};
                    static constexpr int kT6F[4]     = {0, 1, 5, 9};
                    static constexpr int kT6L[3]     = {2, 3, 6};
                    static constexpr int kT6R[3]     = {4, 7, 8};
                    static constexpr int kT5F[2]     = {0, 5};
                    static constexpr int kT5L[4]     = {1, 2, 3, 6};
                    static constexpr int kT5R[4]     = {4, 7, 9, 8};
                    auto build_lr5_map = [](const int Lp[5], const int Rp[5]) -> CanonMapPairs {
                        CanonMapPairs mc;
                        mc.pairs.reserve(29450u);
                        mc.selfs.reserve(256u);
                        uint8_t d[10];
                        for (uint32_t s = 0; s < 59049u; ++s) {
                            uint32_t tmp = s;
                            for (int i = 0; i < 10; ++i) { d[i] = static_cast<uint8_t>(tmp % 3u); tmp /= 3u; }
                            uint8_t rd[10];
                            for (int j = 0; j < 5; ++j) {
                                rd[Lp[j]] = d[Rp[j]];
                                rd[Rp[j]] = d[Lp[j]];
                            }
                            uint32_t rs = 0u;
                            for (int i = 0; i < 10; ++i) rs += static_cast<uint32_t>(rd[i]) * kPow3[i];
                            if (s > rs) continue;
                            uint32_t L = 0u, R = 0u;
                            for (int j = 0; j < 5; ++j) {
                                L += static_cast<uint32_t>(d[Lp[j]]) * kPow3[j];
                                R += static_cast<uint32_t>(d[Rp[j]]) * kPow3[j];
                            }
                            const uint16_t cidx = static_cast<uint16_t>(canon_lr5(static_cast<uint16_t>((R << 8) | L)));
                            if (s == rs) mc.selfs.push_back({static_cast<uint16_t>(s), cidx});
                            else         mc.pairs.push_back({static_cast<uint16_t>(s), static_cast<uint16_t>(rs), cidx});
                        }
                        return mc;
                    };
                    auto build_f4lr3_map = [](const int Fp[4], const int Lp[3], const int Rp[3]) -> CanonMapPairs {
                        CanonMapPairs mc;
                        mc.pairs.reserve(28600u);
                        mc.selfs.reserve(2200u);
                        uint8_t d[10];
                        for (uint32_t s = 0; s < 59049u; ++s) {
                            uint32_t tmp = s;
                            for (int i = 0; i < 10; ++i) { d[i] = static_cast<uint8_t>(tmp % 3u); tmp /= 3u; }
                            uint8_t rd[10];
                            for (int j = 0; j < 4; ++j) rd[Fp[j]] = d[Fp[j]];
                            for (int j = 0; j < 3; ++j) {
                                rd[Lp[j]] = d[Rp[j]];
                                rd[Rp[j]] = d[Lp[j]];
                            }
                            uint32_t rs = 0u;
                            for (int i = 0; i < 10; ++i) rs += static_cast<uint32_t>(rd[i]) * kPow3[i];
                            if (s > rs) continue;
                            uint32_t F = 0u, L = 0u, R = 0u;
                            for (int j = 0; j < 4; ++j) F += static_cast<uint32_t>(d[Fp[j]]) * kPow3[j];
                            for (int j = 0; j < 3; ++j) {
                                L += static_cast<uint32_t>(d[Lp[j]]) * kPow3[j];
                                R += static_cast<uint32_t>(d[Rp[j]]) * kPow3[j];
                            }
                            const uint16_t cidx = static_cast<uint16_t>(canon_f4lr3(static_cast<uint16_t>(F + L * 81u + R * 2187u)));
                            if (s == rs) mc.selfs.push_back({static_cast<uint16_t>(s), cidx});
                            else         mc.pairs.push_back({static_cast<uint16_t>(s), static_cast<uint16_t>(rs), cidx});
                        }
                        return mc;
                    };
                    auto build_f2lr4_map = [](const int Fp[2], const int Lp[4], const int Rp[4]) -> CanonMapPairs {
                        CanonMapPairs mc;
                        mc.pairs.reserve(29200u);
                        mc.selfs.reserve(800u);
                        uint8_t d[10];
                        for (uint32_t s = 0; s < 59049u; ++s) {
                            uint32_t tmp = s;
                            for (int i = 0; i < 10; ++i) { d[i] = static_cast<uint8_t>(tmp % 3u); tmp /= 3u; }
                            uint8_t rd[10];
                            for (int j = 0; j < 2; ++j) rd[Fp[j]] = d[Fp[j]];
                            for (int j = 0; j < 4; ++j) {
                                rd[Lp[j]] = d[Rp[j]];
                                rd[Rp[j]] = d[Lp[j]];
                            }
                            uint32_t rs = 0u;
                            for (int i = 0; i < 10; ++i) rs += static_cast<uint32_t>(rd[i]) * kPow3[i];
                            if (s > rs) continue;
                            uint32_t F = 0u, L = 0u, R = 0u;
                            for (int j = 0; j < 2; ++j) F += static_cast<uint32_t>(d[Fp[j]]) * kPow3[j];
                            for (int j = 0; j < 4; ++j) {
                                L += static_cast<uint32_t>(d[Lp[j]]) * kPow3[j];
                                R += static_cast<uint32_t>(d[Rp[j]]) * kPow3[j];
                            }
                            const uint16_t cidx = static_cast<uint16_t>(canon_f2lr4(static_cast<uint16_t>(F + L * 9u + R * 729u)));
                            if (s == rs) mc.selfs.push_back({static_cast<uint16_t>(s), cidx});
                            else         mc.pairs.push_back({static_cast<uint16_t>(s), static_cast<uint16_t>(rs), cidx});
                        }
                        return mc;
                    };
                    return CanonV3Tables{
                        build_lr5_map(kLr5L, kLr5R),
                        build_lr5_map(kT15L, kT15R),
                        build_f4lr3_map(kT2F, kT2L, kT2R),
                        build_f4lr3_map(kT3F, kT3L, kT3R),
                        build_f4lr3_map(kT6F, kT6L, kT6R),
                        build_f2lr4_map(kT5F, kT5L, kT5R)
                    };
                }();

                HugePageBuffer<CanonStageTableV3> tmp;
                tmp.assign(static_cast<size_t>(n_stages), CanonStageTableV3{});
                for (int st = 0; st < n_stages; ++st) {
                    const auto& src_t = stages[static_cast<size_t>(st)];
                    auto& dst_t       = tmp[static_cast<size_t>(st)];
                    std::memcpy(dst_t.w_i16, src_t.w_i16, sizeof(dst_t.w_i16));
                    std::memcpy(dst_t.surplus, src_t.surplus, sizeof(dst_t.surplus));
                    std::memcpy(dst_t.parity_lut, src_t.parity_lut, sizeof(dst_t.parity_lut));
                    std::memcpy(dst_t.potmob_diff, src_t.potmob_diff, sizeof(dst_t.potmob_diff));
                    std::memcpy(dst_t.edge_stab_diff, src_t.edge_stab_diff, sizeof(dst_t.edge_stab_diff));
                    dst_t.linear_bias   = src_t.linear_bias;
                    dst_t.stage_shift_a = src_t.stage_shift_a;
                    dst_t.stage_shift_b = src_t.stage_shift_b;
                    dst_t.stage_shift_c = src_t.stage_shift_c;

                    for (int tid = 0; tid < 16; ++tid) {
                        const int cls = kTypeCls[tid];
                        if (cls < 0) continue;
                        const int8_t* sw = src_t.w_i8 + kV3I8Off[static_cast<size_t>(tid)];
                        int8_t* dw       = dst_t.w_i8 + kV3CanonI8Off[static_cast<size_t>(tid)];
                        if (cls == 0) {
                            std::memcpy(dw, sw, 59049u);
                            continue;
                        }
                        const CanonMapPairs* mc = nullptr;
                        if (tid == 15)     mc = &ct.m_t15;
                        else if (cls == 1) mc = &ct.m_lr5;
                        else if (tid == 2) mc = &ct.m_t2;
                        else if (tid == 3) mc = &ct.m_t3;
                        else if (tid == 6) mc = &ct.m_t6;
                        else               mc = &ct.m_t5;
                        for (const auto& pr : mc->pairs) {
                            const int8_t v = sw[pr.s];
                            if (__builtin_expect(v != sw[pr.r], 0)) {
                                canon_stages.clear();
                                return false;
                            }
                            dw[pr.cidx] = v;
                        }
                        for (const auto& sf : mc->selfs) {
                            dw[sf.cidx] = sw[sf.s];
                        }
                    }
                }
                canon_stages = std::move(tmp);
                return true;
            }
        }

        bool has_folded_fm8() const noexcept {
            return PatternVer >= 3 && !fm_table8.empty() && fm_table8[0].enabled != 0u;
        }

        bool has_folded_fm() const noexcept {
            return has_folded_fm16() || has_folded_fm8();
        }

        int fm_rank() const noexcept {
            return has_folded_fm8() ? 8 : (has_folded_fm16() ? 16 : 0);
        }

        bool has_folded_fm16_v2() const noexcept {
            return has_folded_fm16() && !fm_v2_head.empty() && fm_v2_head[0].enabled != 0u;
        }

        bool has_folded_fm8_v2() const noexcept {
            return has_folded_fm8() && !fm_v2_head8.empty() && fm_v2_head8[0].enabled != 0u;
        }

        bool has_folded_fm_v2() const noexcept {
            return has_folded_fm16_v2() || has_folded_fm8_v2();
        }

        const FoldedFmV2Head* fm_v2_ptr16() const noexcept {
            return has_folded_fm16_v2() ? fm_v2_head.data() : nullptr;
        }

        const FoldedFmV2Head8* fm_v2_ptr8() const noexcept {
            return has_folded_fm8_v2() ? fm_v2_head8.data() : nullptr;
        }

        size_t memory_bytes() const noexcept {
            if constexpr (PatternVer >= 2) {
                return stages.size() * sizeof(StageTable)
                     + var_stages.size() * sizeof(VarStageTable)
                     + fm_table.size() * sizeof(FoldedFmTable)
                     + fm_table8.size() * sizeof(FoldedFmTable8)
                     + fm_v2_head.size() * sizeof(FoldedFmV2Head)
                     + fm_v2_head8.size() * sizeof(FoldedFmV2Head8)
                     + ds_table.size() * sizeof(DualScreluTable)
                     + ds_table32.size() * sizeof(DualScreluTable32)
                     + ds_l2_head.size() * sizeof(DualScreluL2Head)
                     + ds_pat_ext32.size() * sizeof(DualScreluPatExt32);
            } else {
                return stages.size() * sizeof(StageTable);
            }
        }

        uint8_t* var_ptr(int st) noexcept {
            if constexpr (PatternVer >= 2) {
                return var_stages[static_cast<size_t>(st)].var;
            } else {
                return stages[static_cast<size_t>(st)].var;
            }
        }

        const uint8_t* var_ptr(int st) const noexcept {
            if constexpr (PatternVer >= 2) {
                return var_stages[static_cast<size_t>(st)].var;
            } else {
                return stages[static_cast<size_t>(st)].var;
            }
        }

        // Symmetrize weights:
        //   - D4 stabilizer orbit only for w[] (preserves tempo/parity/zugzwang)
        //   - G x Z2 combined orbit for var[] (even under color inversion)
        void symmetrize() {
            const auto& tbl = tables();
            uint32_t pow3_arr[11];
            pow3_arr[0] = 1;
            for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;

            for (int tid = 0; tid < kNumTypes; ++tid) {
                const auto& ts = tbl.types[static_cast<size_t>(tid)];
                const int k = ts.num_cells;
                const uint32_t sc = ts.state_count;
                const uint32_t max_i = sc - 1u;
                std::vector<uint8_t> digits(static_cast<size_t>(k), 0);

                auto min_orbit = [&](uint32_t s) noexcept -> uint32_t {
                    uint32_t tmp = s;
                    for (int i = 0; i < k; ++i) {
                        digits[static_cast<size_t>(i)] = static_cast<uint8_t>(tmp % 3u);
                        tmp /= 3u;
                    }
                    uint32_t canon = s;
                    for (int si = 1; si < ts.num_stab; ++si) {
                        uint32_t ps = 0;
                        for (int i = 0; i < k; ++i) {
                            ps += static_cast<uint32_t>(digits[ts.stab_perms[si][i]]) * pow3_arr[i];
                        }
                        if (ps < canon) canon = ps;
                    }
                    return canon;
                };

                std::vector<uint32_t> d4_canon(sc);
                std::vector<uint32_t> gz2_canon;
                if (ts.has_var) gz2_canon.resize(sc);
                for (uint32_t s = 0; s < sc; ++s) {
                    const uint32_t cp = min_orbit(s);
                    d4_canon[s] = cp;
                    if (ts.has_var) {
                        const uint32_t cn = min_orbit(max_i - s);
                        gz2_canon[s] = std::min(cp, cn);
                    }
                }

                const int n_stages = num_stages();
                for (int st = 0; st < n_stages; ++st) {
                    auto& tab = stages[static_cast<size_t>(st)];
                    std::vector<int64_t> w_sum(sc, 0);
                    std::vector<uint32_t> w_cnt(sc, 0);
                    if constexpr (PatternVer >= 3) {
                        if (v3_is_i16_type(tid)) {
                            int16_t* wp = tab.w_i16 + kV3I16Off[static_cast<size_t>(tid)];
                            for (uint32_t s = 0; s < sc; ++s) {
                                const uint32_t c = d4_canon[s];
                                w_sum[c] += wp[s];
                                w_cnt[c] += 1u;
                            }
                            for (uint32_t s = 0; s < sc; ++s) {
                                const uint32_t c = d4_canon[s];
                                const int64_t avg = std::llround(static_cast<double>(w_sum[c]) / static_cast<double>(w_cnt[c]));
                                wp[s] = static_cast<int16_t>(std::clamp<int64_t>(avg, -32767, 32767));
                            }
                        } else {
                            int8_t* wp = tab.w_i8 + kV3I8Off[static_cast<size_t>(tid)];
                            for (uint32_t s = 0; s < sc; ++s) {
                                const uint32_t c = d4_canon[s];
                                w_sum[c] += wp[s];
                                w_cnt[c] += 1u;
                            }
                            for (uint32_t s = 0; s < sc; ++s) {
                                const uint32_t c = d4_canon[s];
                                const int64_t avg = std::llround(static_cast<double>(w_sum[c]) / static_cast<double>(w_cnt[c]));
                                wp[s] = static_cast<int8_t>(std::clamp<int64_t>(avg, -127, 127));
                            }
                        }
                    } else {
                        int16_t* wp = tab.w + ts.w_offset;
                        for (uint32_t s = 0; s < sc; ++s) {
                            const uint32_t c = d4_canon[s];
                            w_sum[c] += wp[s];
                            w_cnt[c] += 1u;
                        }
                        for (uint32_t s = 0; s < sc; ++s) {
                            const uint32_t c = d4_canon[s];
                            const int64_t avg = std::llround(static_cast<double>(w_sum[c]) / static_cast<double>(w_cnt[c]));
                            wp[s] = static_cast<int16_t>(std::clamp<int64_t>(avg, -32767, 32767));
                        }
                    }

                    if (ts.has_var) {
                        uint8_t* vp = var_ptr(st) + ts.var_offset;
                        std::vector<uint64_t> v_sum(sc, 0);
                        std::vector<uint32_t> v_cnt(sc, 0);
                        for (uint32_t s = 0; s < sc; ++s) {
                            const uint32_t c = gz2_canon[s];
                            v_sum[c] += vp[s];
                            v_cnt[c] += 1u;
                        }
                        for (uint32_t s = 0; s < sc; ++s) {
                            const uint32_t c = gz2_canon[s];
                            const uint64_t avg = (v_sum[c] + v_cnt[c] / 2u) / v_cnt[c];
                            vp[s] = static_cast<uint8_t>(std::min<uint64_t>(avg, 255u));
                        }
                    }
                }
            }
            if constexpr (PatternVer >= 3) {
                static constexpr uint8_t kParityCanon[kParityStates] = {
                    0, 1, 1, 3, 1, 5, 3, 7, 1, 3, 5, 7, 3, 7, 7, 15
                };
                const int n_stages = num_stages();
                for (int st = 0; st < n_stages; ++st) {
                    auto& tab = stages[static_cast<size_t>(st)];
                    int64_t p_sum[kParityStates]{};
                    uint32_t p_cnt[kParityStates]{};
                    for (int m = 0; m < kParityStates; ++m) {
                        const uint8_t c = kParityCanon[m];
                        p_sum[c] += tab.parity_lut[m];
                        p_cnt[c] += 1u;
                    }
                    for (int m = 0; m < kParityStates; ++m) {
                        const uint8_t c = kParityCanon[m];
                        const int64_t avg = std::llround(static_cast<double>(p_sum[c]) / static_cast<double>(p_cnt[c]));
                        tab.parity_lut[m] = static_cast<int16_t>(std::clamp<int64_t>(avg, -32767, 32767));
                    }
                }
                if (!fm_table.empty()) {
                    symmetrize_folded_fm(fm_table[0]);
                }
                if (!fm_table8.empty()) {
                    symmetrize_folded_fm(fm_table8[0]);
                }
                if (!ds_table.empty()) {
                    symmetrize_dual_screlu(ds_table[0]);
                }
                if (!ds_table32.empty()) {
                    symmetrize_dual_screlu(ds_table32[0]);
                }
                if (!ds_pat_ext32.empty()) {
                    symmetrize_dual_screlu_pat_ext(ds_pat_ext32[0]);
                }
                if constexpr (PatternVer == 3) {
                    canon_stages.clear();
                    canon_pending_.val.store(1u, std::memory_order_release);
                    rt_v3_cache_.reset();
                }
            }
        }

        bool save(const std::string& path) const {
            const int n_stages = num_stages();
            if (n_stages != kDefaultStages && n_stages != kMaxStages) return false;
            const uint64_t stages_bytes = static_cast<uint64_t>(n_stages) * sizeof(StageTable);
            uint64_t payload = stages_bytes;
            uint64_t csum    = 0xCBF29CE484222325ULL;
            csum = p2core_fnv1a64_update(csum, stages.data(), static_cast<size_t>(stages_bytes));
            if constexpr (PatternVer >= 2) {
                if (static_cast<int>(var_stages.size()) != n_stages) return false;
                const uint64_t var_bytes = static_cast<uint64_t>(n_stages) * sizeof(VarStageTable);
                payload += var_bytes;
                csum = p2core_fnv1a64_update(csum, var_stages.data(), static_cast<size_t>(var_bytes));
            }
            const bool save_ds32    = has_dual_screlu32();
            const bool save_ds_pat8 = save_ds32 && has_dual_screlu_pat8();
            const bool save_ds_l2   = save_ds32 && has_dual_screlu_l2();
            const bool save_ds16    = !save_ds32 && has_dual_screlu16();
            const bool save_ds      = save_ds32 || save_ds16;
            const bool save_fm16    = !save_ds && has_folded_fm16();
            const bool save_fm8     = !save_ds && !save_fm16 && has_folded_fm8();
            const bool save_fm16_v2 = save_fm16 && has_folded_fm16_v2();
            const bool save_fm8_v2  = save_fm8 && has_folded_fm8_v2();
            if constexpr (PatternVer >= 3) {
                if (save_ds32) {
                    payload += sizeof(DualScreluTable32);
                    csum = p2core_fnv1a64_update(csum, ds_table32.data(), sizeof(DualScreluTable32));
                    if (save_ds_pat8) {
                        payload += sizeof(DualScreluPatExt32);
                        csum = p2core_fnv1a64_update(csum, ds_pat_ext32.data(), sizeof(DualScreluPatExt32));
                    }
                    if (save_ds_l2) {
                        payload += sizeof(DualScreluL2Head);
                        csum = p2core_fnv1a64_update(csum, ds_l2_head.data(), sizeof(DualScreluL2Head));
                    }
                } else if (save_ds16) {
                    payload += sizeof(DualScreluTable);
                    csum = p2core_fnv1a64_update(csum, ds_table.data(), sizeof(DualScreluTable));
                } else if (save_fm16) {
                    payload += sizeof(FoldedFmTable);
                    csum = p2core_fnv1a64_update(csum, fm_table.data(), sizeof(FoldedFmTable));
                    if (save_fm16_v2) {
                        payload += sizeof(FoldedFmV2Head);
                        csum = p2core_fnv1a64_update(csum, fm_v2_head.data(), sizeof(FoldedFmV2Head));
                    }
                } else if (save_fm8) {
                    payload += sizeof(FoldedFmTable8);
                    csum = p2core_fnv1a64_update(csum, fm_table8.data(), sizeof(FoldedFmTable8));
                    if (save_fm8_v2) {
                        payload += sizeof(FoldedFmV2Head8);
                        csum = p2core_fnv1a64_update(csum, fm_v2_head8.data(), sizeof(FoldedFmV2Head8));
                    }
                }
            }

            P2CoreHeader hdr{};
            std::memcpy(hdr.magic, "P2CORE64", 8);
            hdr.version          = static_cast<uint32_t>(PatternVer);
            hdr.num_stages       = static_cast<uint32_t>(n_stages);
            hdr.total_states     = static_cast<uint32_t>(kTotalStates);
            hdr.var_states       = static_cast<uint32_t>(kVarStates);
            hdr.payload_bytes    = payload;
            hdr.checksum_fnv1a64 = csum;
            if constexpr (PatternVer >= 3) {
                hdr.reserved[0] |= kV3FlagStageShifts;
                if (save_ds32) {
                    hdr.reserved[0] |= kV3FlagDualScrelu32;
                    if (save_ds_pat8) hdr.reserved[0] |= kV3FlagDualScreluPat8;
                    if (save_ds_l2)   hdr.reserved[0] |= kV3FlagDualScreluL2;
                } else if (save_ds16) hdr.reserved[0] |= kV3FlagDualScrelu;
                else if (save_fm16) hdr.reserved[0] |= kV3FlagFoldedFm;
                else if (save_fm8)  hdr.reserved[0] |= kV3FlagFoldedFm8;
                if (save_fm16_v2 || save_fm8_v2) hdr.reserved[0] |= kV3FlagFoldedFmV2;
            }

            struct FileCloser {
                void operator()(FILE* f) const noexcept {
                    if (f) std::fclose(f);
                }
            };
            std::unique_ptr<FILE, FileCloser> fp(std::fopen(path.c_str(), "wb"));
            if (!fp) return false;
            bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, fp.get()) == 1) &&
                      (std::fwrite(stages.data(), sizeof(StageTable), static_cast<size_t>(n_stages), fp.get()) == static_cast<size_t>(n_stages));
            if constexpr (PatternVer >= 2) {
                ok = ok && (std::fwrite(var_stages.data(), sizeof(VarStageTable), static_cast<size_t>(n_stages), fp.get()) == static_cast<size_t>(n_stages));
            }
            if constexpr (PatternVer >= 3) {
                if (save_ds32) {
                    ok = ok && (std::fwrite(ds_table32.data(), sizeof(DualScreluTable32), 1, fp.get()) == 1);
                    if (save_ds_pat8) {
                        ok = ok && (std::fwrite(ds_pat_ext32.data(), sizeof(DualScreluPatExt32), 1, fp.get()) == 1);
                    }
                    if (save_ds_l2) {
                        ok = ok && (std::fwrite(ds_l2_head.data(), sizeof(DualScreluL2Head), 1, fp.get()) == 1);
                    }
                } else if (save_ds16) {
                    ok = ok && (std::fwrite(ds_table.data(), sizeof(DualScreluTable), 1, fp.get()) == 1);
                } else if (save_fm16) {
                    ok = ok && (std::fwrite(fm_table.data(), sizeof(FoldedFmTable), 1, fp.get()) == 1);
                    if (save_fm16_v2) {
                        ok = ok && (std::fwrite(fm_v2_head.data(), sizeof(FoldedFmV2Head), 1, fp.get()) == 1);
                    }
                } else if (save_fm8) {
                    ok = ok && (std::fwrite(fm_table8.data(), sizeof(FoldedFmTable8), 1, fp.get()) == 1);
                    if (save_fm8_v2) {
                        ok = ok && (std::fwrite(fm_v2_head8.data(), sizeof(FoldedFmV2Head8), 1, fp.get()) == 1);
                    }
                }
            }
            return ok;
        }

        bool load(const std::string& path) {
            struct FileCloser {
                void operator()(FILE* f) const noexcept {
                    if (f) std::fclose(f);
                }
            };
            std::unique_ptr<FILE, FileCloser> fp(std::fopen(path.c_str(), "rb"));
            if (!fp) return false;
            (void)std::setvbuf(fp.get(), nullptr, _IOFBF, 262144);
            P2CoreHeader hdr{};
            if (std::fread(&hdr, sizeof(hdr), 1, fp.get()) != 1) {
                return false;
            }
            if (std::memcmp(hdr.magic, "P2CORE64", 8) != 0 ||
                hdr.version != static_cast<uint32_t>(PatternVer) ||
                (hdr.num_stages != static_cast<uint32_t>(kDefaultStages) &&
                 hdr.num_stages != static_cast<uint32_t>(kMaxStages)) ||
                hdr.total_states != static_cast<uint32_t>(kTotalStates) ||
                hdr.var_states != static_cast<uint32_t>(kVarStates)) {
                return false;
            }
            const bool has_fm16  = (PatternVer >= 3) && ((hdr.reserved[0] & kV3FlagFoldedFm) != 0u);
            const bool has_fm8   = (PatternVer >= 3) && ((hdr.reserved[0] & kV3FlagFoldedFm8) != 0u);
            const bool has_fm_v2 = (PatternVer >= 3) && ((hdr.reserved[0] & kV3FlagFoldedFmV2) != 0u);
            const bool has_ds      = (PatternVer >= 3) && ((hdr.reserved[0] & kV3FlagDualScrelu) != 0u);
            const bool has_ds32    = (PatternVer >= 3) && ((hdr.reserved[0] & kV3FlagDualScrelu32) != 0u);
            const bool has_ds_l2   = (PatternVer >= 3) && ((hdr.reserved[0] & kV3FlagDualScreluL2) != 0u);
            const bool has_ds_pat8 = (PatternVer >= 3) && ((hdr.reserved[0] & kV3FlagDualScreluPat8) != 0u);
            if (has_fm16 && has_fm8) return false;
            if (has_fm_v2 && !has_fm16 && !has_fm8) return false;
            if ((has_ds && has_ds32) || ((has_ds || has_ds32) && (has_fm16 || has_fm8 || has_fm_v2))) return false;
            if ((has_ds_l2 || has_ds_pat8) && !has_ds32) return false;
            if (has_ds_pat8 && PatternVer != 3) return false;
            const uint64_t stages_bytes = static_cast<uint64_t>(hdr.num_stages) * sizeof(StageTable);
            uint64_t expected_payload = stages_bytes;
            if constexpr (PatternVer >= 2) {
                expected_payload += static_cast<uint64_t>(hdr.num_stages) * sizeof(VarStageTable);
            }
            if constexpr (PatternVer >= 3) {
                if (has_ds32) {
                    expected_payload += sizeof(DualScreluTable32);
                    if (has_ds_pat8) expected_payload += sizeof(DualScreluPatExt32);
                    if (has_ds_l2)   expected_payload += sizeof(DualScreluL2Head);
                } else if (has_ds) {
                    expected_payload += sizeof(DualScreluTable);
                } else if (has_fm16) {
                    expected_payload += sizeof(FoldedFmTable);
                    if (has_fm_v2) expected_payload += sizeof(FoldedFmV2Head);
                } else if (has_fm8) {
                    expected_payload += sizeof(FoldedFmTable8);
                    if (has_fm_v2) expected_payload += sizeof(FoldedFmV2Head8);
                }
            }
            if (hdr.payload_bytes != expected_payload) {
                return false;
            }
            auto read_and_hash = [&](void* dst, size_t bytes, uint64_t& h) noexcept -> bool {
                auto* out = static_cast<uint8_t*>(dst);
                size_t rem = bytes;
                while (rem > 0u) {
                    const size_t chunk = (rem > 262144u) ? 262144u : rem;
                    if (std::fread(out, 1, chunk, fp.get()) != chunk) return false;
                    h = p2core_fnv1a64_update(h, out, chunk);
                    out += chunk;
                    rem -= chunk;
                }
                return true;
            };
            HugePageBuffer<StageTable> tmp(static_cast<size_t>(hdr.num_stages));
            uint64_t csum = 0xCBF29CE484222325ULL;
            if (!read_and_hash(tmp.data(), static_cast<size_t>(stages_bytes), csum)) {
                return false;
            }
            if constexpr (PatternVer >= 2) {
                HugePageBuffer<VarStageTable> tmp_v(static_cast<size_t>(hdr.num_stages));
                const uint64_t var_bytes = static_cast<uint64_t>(hdr.num_stages) * sizeof(VarStageTable);
                if (!read_and_hash(tmp_v.data(), static_cast<size_t>(var_bytes), csum)) {
                    return false;
                }

                HugePageBuffer<FoldedFmTable> tmp_fm16;
                HugePageBuffer<FoldedFmTable8> tmp_fm8;
                HugePageBuffer<FoldedFmV2Head> tmp_v2_16;
                HugePageBuffer<FoldedFmV2Head8> tmp_v2_8;
                HugePageBuffer<DualScreluTable> tmp_ds;
                HugePageBuffer<DualScreluTable32> tmp_ds32;
                HugePageBuffer<DualScreluPatExt32> tmp_ds_pat_ext;
                HugePageBuffer<DualScreluL2Head> tmp_ds_l2;
                if constexpr (PatternVer >= 3) {
                    if (has_ds32) {
                        tmp_ds32.resize(1);
                        if (std::fread(tmp_ds32.data(), sizeof(DualScreluTable32), 1, fp.get()) != 1) {
                            return false;
                        }
                        csum = p2core_fnv1a64_update(csum, tmp_ds32.data(), sizeof(DualScreluTable32));
                        if (has_ds_pat8) {
                            tmp_ds_pat_ext.resize(1);
                            if (std::fread(tmp_ds_pat_ext.data(), sizeof(DualScreluPatExt32), 1, fp.get()) != 1) {
                                return false;
                            }
                            csum = p2core_fnv1a64_update(csum, tmp_ds_pat_ext.data(), sizeof(DualScreluPatExt32));
                        }
                        if (has_ds_l2) {
                            tmp_ds_l2.resize(1);
                            if (std::fread(tmp_ds_l2.data(), sizeof(DualScreluL2Head), 1, fp.get()) != 1) {
                                return false;
                            }
                            csum = p2core_fnv1a64_update(csum, tmp_ds_l2.data(), sizeof(DualScreluL2Head));
                        }
                    } else if (has_ds) {
                        tmp_ds.resize(1);
                        if (std::fread(tmp_ds.data(), sizeof(DualScreluTable), 1, fp.get()) != 1) {
                            return false;
                        }
                        csum = p2core_fnv1a64_update(csum, tmp_ds.data(), sizeof(DualScreluTable));
                    } else if (has_fm16) {
                        tmp_fm16.resize(1);
                        if (std::fread(tmp_fm16.data(), sizeof(FoldedFmTable), 1, fp.get()) != 1) {
                            return false;
                        }
                        csum = p2core_fnv1a64_update(csum, tmp_fm16.data(), sizeof(FoldedFmTable));
                        if (has_fm_v2) {
                            tmp_v2_16.resize(1);
                            if (std::fread(tmp_v2_16.data(), sizeof(FoldedFmV2Head), 1, fp.get()) != 1) {
                                return false;
                            }
                            csum = p2core_fnv1a64_update(csum, tmp_v2_16.data(), sizeof(FoldedFmV2Head));
                        }
                    } else if (has_fm8) {
                        tmp_fm8.resize(1);
                        if (std::fread(tmp_fm8.data(), sizeof(FoldedFmTable8), 1, fp.get()) != 1) {
                            return false;
                        }
                        csum = p2core_fnv1a64_update(csum, tmp_fm8.data(), sizeof(FoldedFmTable8));
                        if (has_fm_v2) {
                            tmp_v2_8.resize(1);
                            if (std::fread(tmp_v2_8.data(), sizeof(FoldedFmV2Head8), 1, fp.get()) != 1) {
                                return false;
                            }
                            csum = p2core_fnv1a64_update(csum, tmp_v2_8.data(), sizeof(FoldedFmV2Head8));
                        }
                    }
                }
                fp.reset();
                if (csum != hdr.checksum_fnv1a64) return false;
                if constexpr (PatternVer >= 3) {
                    if ((hdr.reserved[0] & kV3FlagStageShifts) == 0u) {
                        for (size_t st = 0; st < static_cast<size_t>(hdr.num_stages); ++st) {
                            tmp[st].stage_shift_a = 7u;
                            tmp[st].stage_shift_b = 6u;
                            tmp[st].stage_shift_c = 6u;
                        }
                    } else {
                        for (size_t st = 0; st < static_cast<size_t>(hdr.num_stages); ++st) {
                            const uint8_t sa = tmp[st].stage_shift_a;
                            const uint8_t sb = tmp[st].stage_shift_b;
                            const uint8_t sc = tmp[st].stage_shift_c;
                            if (sa < 4u || sa > 7u || sb < 4u || sb > 7u || sc < 4u || sc > 7u) {
                                return false;
                            }
                        }
                    }
                    for (size_t st = 0; st < static_cast<size_t>(hdr.num_stages); ++st) {
                        for (int j = 0; j < kQuadBilinearDim; ++j) {
                            if (!std::isfinite(tmp[st].qb_w[j])) return false;
                        }
                    }
                    auto validate_fm = [](const auto& fm) noexcept -> bool {
                        for (int st = 0; st < kMaxStages; ++st) {
                            for (int f = 0; f < fm.kRank; ++f) {
                                if (fm.alpha[st][f] < -4096 || fm.alpha[st][f] > 4096) return false;
                                if (fm.fm_bias[st][f] < -1024 || fm.fm_bias[st][f] > 1024) return false;
                            }
                        }
                        return true;
                    };
                    auto validate_fm_v2 = [](const auto& v2) noexcept -> bool {
                        for (int st = 0; st < kMaxStages; ++st) {
                            for (int j = 0; j < v2.kHalf; ++j) {
                                if (v2.stages[st].gamma[j] < -4096 || v2.stages[st].gamma[j] > 4096) return false;
                            }
                            for (int f = 0; f < v2.kRank; ++f) {
                                if (v2.stages[st].beta[f] < -4096 || v2.stages[st].beta[f] > 4096) return false;
                            }
                        }
                        return true;
                    };
                    auto validate_ds = [](const auto& ds) noexcept -> bool {
                        using DsT = std::decay_t<decltype(ds)>;
                        if (ds.use_exact_mob > 1u) return false;
                        for (int st = 0; st < kMaxStages; ++st) {
                            const auto& sd = ds.stages[st];
                            for (int f = 0; f < DsT::kRank; ++f) {
                                if (sd.w_pos[f] < -4096 || sd.w_pos[f] > 4096) return false;
                                if (sd.w_neg[f] < -4096 || sd.w_neg[f] > 4096) return false;
                                if (sd.bias[f]  < -1024 || sd.bias[f]  > 1024) return false;
                            }
                            for (int m = 0; m < kMobStates; ++m) {
                                if (sd.lin_mymob[m]  < -32767 || sd.lin_mymob[m]  > 32767) return false;
                                if (sd.lin_oppmob[m] < -32767 || sd.lin_oppmob[m] > 32767) return false;
                            }
                            for (int d = 0; d < kMobDiffStates; ++d) {
                                if (sd.lin_mob_diff[d] < -32767 || sd.lin_mob_diff[d] > 32767) return false;
                            }
                        }
                        return true;
                    };
                    auto validate_ds_l2 = [](const DualScreluL2Head& l2) noexcept -> bool {
                        for (int st = 0; st < kMaxStages; ++st) {
                            const auto& sd2 = l2.stages[st];
                            for (int j = 0; j < kDsL2Dim; ++j) {
                                if (sd2.b1[j] < -1024 || sd2.b1[j] > 1024) return false;
                                if (sd2.w2[j] < -4096 || sd2.w2[j] > 4096) return false;
                            }
                        }
                        return true;
                    };
                    if (has_ds32 && !validate_ds(tmp_ds32[0])) return false;
                    if (has_ds_l2 && !validate_ds_l2(tmp_ds_l2[0])) return false;
                    if (has_ds   && !validate_ds(tmp_ds[0]))   return false;
                    if (has_fm16 && !validate_fm(tmp_fm16[0])) return false;
                    if (has_fm8  && !validate_fm(tmp_fm8[0]))  return false;
                    if (has_fm_v2 && has_fm16 && !validate_fm_v2(tmp_v2_16[0])) return false;
                    if (has_fm_v2 && has_fm8  && !validate_fm_v2(tmp_v2_8[0]))  return false;
                }
                stages     = std::move(tmp);
                var_stages = std::move(tmp_v);
                if (has_ds32) {
                    ds_table32 = std::move(tmp_ds32);
                    if (has_ds_pat8) ds_pat_ext32 = std::move(tmp_ds_pat_ext);
                    else             ds_pat_ext32.clear();
                    if (has_ds_l2)   ds_l2_head = std::move(tmp_ds_l2);
                    else             ds_l2_head.clear();
                    ds_table.clear();
                    fm_table.clear();
                    fm_table8.clear();
                    fm_v2_head.clear();
                    fm_v2_head8.clear();
                } else if (has_ds) {
                    ds_table = std::move(tmp_ds);
                    ds_table32.clear();
                    ds_l2_head.clear();
                    ds_pat_ext32.clear();
                    fm_table.clear();
                    fm_table8.clear();
                    fm_v2_head.clear();
                    fm_v2_head8.clear();
                } else if (has_fm16) {
                    ds_table.clear();
                    ds_table32.clear();
                    ds_l2_head.clear();
                    ds_pat_ext32.clear();
                    fm_table = std::move(tmp_fm16);
                    fm_table8.clear();
                    if (has_fm_v2) {
                        fm_v2_head = std::move(tmp_v2_16);
                        fm_v2_head8.clear();
                    } else {
                        fm_v2_head.clear();
                        fm_v2_head8.clear();
                    }
                } else if (has_fm8) {
                    ds_table.clear();
                    ds_table32.clear();
                    ds_l2_head.clear();
                    ds_pat_ext32.clear();
                    fm_table8 = std::move(tmp_fm8);
                    fm_table.clear();
                    if (has_fm_v2) {
                        fm_v2_head8 = std::move(tmp_v2_8);
                        fm_v2_head.clear();
                    } else {
                        fm_v2_head.clear();
                        fm_v2_head8.clear();
                    }
                } else {
                    ds_table.clear();
                    ds_table32.clear();
                    ds_l2_head.clear();
                    ds_pat_ext32.clear();
                    fm_table.clear();
                    fm_table8.clear();
                    fm_v2_head.clear();
                    fm_v2_head8.clear();
                }
            } else {
                fp.reset();
                if (csum != hdr.checksum_fnv1a64) return false;
                stages = std::move(tmp);
                ds_table.clear();
                ds_table32.clear();
                ds_l2_head.clear();
                ds_pat_ext32.clear();
                fm_table.clear();
                fm_table8.clear();
                fm_v2_head.clear();
                fm_v2_head8.clear();
            }
            if constexpr (PatternVer == 3) {
                canon_stages.clear();
                canon_pending_.val.store(1u, std::memory_order_release);
                rt_v3_cache_.reset();
            }
            return true;
        }
    };

    template <bool IsCanon, typename Self>
    struct WeightsSelector { using type = typename Self::WeightsDef; };
    template <typename Self>
