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

    // E15-A / E19-A: Strictly SPD Congruence Preconditioner
    //   M^{-1} = Q^T block_diag(T_p^{-1}, T_c^{-1}) Q,  Q = [[I, -B^T D_c^{-1}], [0, I]]
    //   + diagonal SPD preconditioner on Coarse-6 / Global-1 blocks (when total_blocks > n_stages)
    struct HierPrecond {
        int    n_stages         = 0;
        int    total_blocks     = 0;
        size_t C_p              = 0u;
        size_t C_c              = 0u;
        size_t stride           = 0u;
        float  le_p             = 0.0f;
        bool   use_thomas       = false;
        bool   use_child_thomas = false;

        std::vector<float> diag_inv;      // [total_blocks * stride]
        std::vector<float> b_pc;          // [n_stages * C_c] Star-Schur coupling b_{s,p,c}
        std::vector<float> thomas_inv_d;  // [n_stages * C_p] stage-major TDMA inverse pivots
        std::vector<float> thomas_inv_dc; // [n_stages * C_c] stage-major TDMA inverse pivots
        std::vector<float> le_c_vec;      // [C_c] per-child even-smoothing coefficient

        static inline float gamma_for_share(uint8_t k) noexcept {
            if (k <= 1u) return 0.85f;
            if (k == 2u) return 0.60f;
            return 0.48f;
        }

        void init(int ns, size_t cp, size_t cc, size_t str, float lameven_p,
                  int tot_blks = -1, bool enable_child_thomas = false,
                  const std::vector<float>* lameven_c = nullptr) {
            n_stages         = ns;
            total_blocks     = (tot_blks >= ns) ? tot_blks : ns;
            C_p              = cp;
            C_c              = cc;
            stride           = str;
            le_p             = lameven_p;
            use_thomas       = (C_p > 0u && n_stages >= 4 && le_p > 0.0f);
            use_child_thomas = (enable_child_thomas && C_c > 0u && n_stages >= 4 && lameven_c != nullptr && lameven_c->size() == C_c);
            diag_inv.assign(static_cast<size_t>(total_blocks) * stride, 1.0f);
            if (C_p > 0u) {
                b_pc.assign(static_cast<size_t>(n_stages) * C_c, 0.0f);
                if (use_thomas) {
                    thomas_inv_d.assign(C_p * static_cast<size_t>(n_stages), 1.0f);
                } else {
                    thomas_inv_d.clear();
                }
            } else {
                b_pc.clear();
                thomas_inv_d.clear();
            }
            if (use_child_thomas) {
                le_c_vec = *lameven_c;
                thomas_inv_dc.assign(C_c * static_cast<size_t>(n_stages), 1.0f);
            } else {
                le_c_vec.clear();
                thomas_inv_dc.clear();
            }
        }

        // Factorize M^{-1} given full Hessian diagonal `diag_full` [total_blocks * stride]
        // and single-sample-only child diagonal `diag_single_c` [n_stages * C_c].
        template <typename StageParFn, typename ParentParFn, typename ChildParFn, typename ElemParFn>
        void factorize(const HierParentMap& hm,
                       const std::vector<float>& diag_full,
                       const std::vector<float>& diag_single_c,
                       StageParFn&& run_stage_parallel,
                       ParentParFn&& run_parent_parallel,
                       ChildParFn&& run_child_parallel,
                       ElemParFn&& run_ms_elem_parallel) {
            const size_t active_len = C_p + C_c;
            if (C_p == 0u) {
                run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                    const size_t off0 = static_cast<size_t>(s0) * stride;
                    const size_t off1 = static_cast<size_t>(s1) * stride;
                    for (size_t i = off0; i < off1; ++i) {
                        diag_inv[i] = 1.0f / std::max(diag_full[i], 1.0e-3f);
                    }
                });
            } else {
                // Stage-parallel: build child inv-diag, b_pc, and Schur complement diagonal S_{s,p}
                std::vector<float> schur_d(static_cast<size_t>(n_stages) * C_p, 1.0f);
                run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                    for (int st = s0; st < s1; ++st) {
                        const float* df  = diag_full.data() + static_cast<size_t>(st) * stride;
                        const float* dsc = diag_single_c.data() + static_cast<size_t>(st) * C_c;
                        float* di        = diag_inv.data() + static_cast<size_t>(st) * stride;
                        float* bs        = b_pc.data() + static_cast<size_t>(st) * C_c;
                        float* sp        = schur_d.data() + static_cast<size_t>(st) * C_p;

                        // Children + bias + surplus inverse diagonal
                        for (size_t c = 0u; c < C_c; ++c) {
                            di[C_p + c] = 1.0f / std::max(df[C_p + c], 1.0e-3f);
                            const uint16_t pid = hm.child_to_parent[c];
                            bs[c] = (pid != HierParentMap::kNoParent)
                                ? (gamma_for_share(hm.parent_share_deg[pid]) * dsc[c])
                                : 0.0f;
                        }
                        for (size_t j = active_len; j < stride; ++j) {
                            di[j] = 1.0f / std::max(df[j], 1.0e-3f);
                        }

                        const float deg_even = ((st >= 2) ? 1.0f : 0.0f) + ((st + 2 < n_stages) ? 1.0f : 0.0f);
                        const float even_diag = use_thomas ? (deg_even * le_p) : 0.0f;

                        for (size_t p = 0u; p < C_p; ++p) {
                            const float dp_full = std::max(df[p], 1.0e-3f);
                            const float dp_base = std::max(dp_full - even_diag, 1.0e-3f);
                            float sub = 0.0f;
                            const uint32_t c0 = hm.p_child_off[p];
                            const uint32_t c1 = hm.p_child_off[p + 1u];
                            for (uint32_t k = c0; k < c1; ++k) {
                                const uint32_t cid = hm.p_child_ids[k];
                                const float bval = bs[cid];
                                if (bval != 0.0f) {
                                    sub += bval * bval * di[C_p + cid];
                                }
                            }
                            const float s_base = std::max(0.10f * dp_base, dp_base - sub);
                            const float s_full = s_base + even_diag;
                            sp[p] = s_full;
                            di[p] = 1.0f / s_full;
                        }
                    }
                });

                if (use_thomas) {
                    // Parent-parallel even/odd tridiagonal LDL^T factorization (stage-major + L2-tiled)
                    run_parent_parallel([&](int /*tid*/, size_t p0, size_t p1) {
                        constexpr size_t kTile = 4096u;
                        const float le2 = le_p * le_p;
                        for (size_t pb = p0; pb < p1; pb += kTile) {
                            const size_t len = std::min(kTile, p1 - pb);
                            for (int par = 0; par < 2; ++par) {
                                if (par >= n_stages) continue;
                                const float* d0_src = schur_d.data() + static_cast<size_t>(par) * C_p + pb;
                                float* inv_cur      = thomas_inv_d.data() + static_cast<size_t>(par) * C_p + pb;
                                for (size_t k = 0; k < len; ++k) {
                                    inv_cur[k] = 1.0f / std::max(d0_src[k], 1.0e-4f);
                                }
                                for (int st = par + 2; st < n_stages; st += 2) {
                                    const float* a_src    = schur_d.data() + static_cast<size_t>(st) * C_p + pb;
                                    const float* inv_prev = thomas_inv_d.data() + static_cast<size_t>(st - 2) * C_p + pb;
                                    float* inv_dst        = thomas_inv_d.data() + static_cast<size_t>(st) * C_p + pb;
                                    for (size_t k = 0; k < len; ++k) {
                                        inv_dst[k] = 1.0f / std::max(a_src[k] - le2 * inv_prev[k], 1.0e-4f);
                                    }
                                }
                            }
                        }
                    });
                }
            }

            if (use_child_thomas) {
                // Child-parallel even/odd tridiagonal LDL^T factorization of T_c (stage-major + L2-tiled)
                run_child_parallel([&](int /*tid*/, size_t c0, size_t c1) {
                    constexpr size_t kTile = 4096u;
                    for (size_t cb = c0; cb < c1; cb += kTile) {
                        const size_t len = std::min(kTile, c1 - cb);
                        const float* lec_p = le_c_vec.data() + cb;
                        for (int par = 0; par < 2; ++par) {
                            if (par >= n_stages) continue;
                            const float* d0_src = diag_full.data() + static_cast<size_t>(par) * stride + C_p + cb;
                            float* inv_cur      = thomas_inv_dc.data() + static_cast<size_t>(par) * C_c + cb;
                            for (size_t k = 0; k < len; ++k) {
                                inv_cur[k] = 1.0f / std::max(d0_src[k], 1.0e-4f);
                            }
                            for (int st = par + 2; st < n_stages; st += 2) {
                                const float* a_src    = diag_full.data() + static_cast<size_t>(st) * stride + C_p + cb;
                                const float* inv_prev = thomas_inv_dc.data() + static_cast<size_t>(st - 2) * C_c + cb;
                                float* inv_dst        = thomas_inv_dc.data() + static_cast<size_t>(st) * C_c + cb;
                                for (size_t k = 0; k < len; ++k) {
                                    const float le2 = lec_p[k] * lec_p[k];
                                    const float a   = std::max(a_src[k], 1.0e-4f);
                                    inv_dst[k] = 1.0f / std::max(a - le2 * inv_prev[k], 1.0e-4f);
                                }
                            }
                        }
                    }
                });
            }

            // Coarse-6 & Global-1 blocks: strictly SPD diagonal on active_len, 0 on unused bias/surplus
            if (total_blocks > n_stages) {
                run_ms_elem_parallel([&](int /*tid*/, size_t j0, size_t j1) {
                    for (int blk = n_stages; blk < total_blocks; ++blk) {
                        const float* df = diag_full.data() + static_cast<size_t>(blk) * stride;
                        float* di       = diag_inv.data() + static_cast<size_t>(blk) * stride;
                        for (size_t j = j0; j < j1; ++j) {
                            di[j] = 1.0f / std::max(df[j], 1.0e-3f);
                        }
                    }
                });
                for (int blk = n_stages; blk < total_blocks; ++blk) {
                    float* di = diag_inv.data() + static_cast<size_t>(blk) * stride;
                    for (size_t j = active_len; j < stride; ++j) {
                        di[j] = 0.0f;
                    }
                }
            }
        }

        // Backward-compatible 3-callback overload
        template <typename StageParFn, typename ParentParFn, typename ChildParFn>
        void factorize(const HierParentMap& hm,
                       const std::vector<float>& diag_full,
                       const std::vector<float>& diag_single_c,
                       StageParFn&& run_stage_parallel,
                       ParentParFn&& run_parent_parallel,
                       ChildParFn&& run_child_parallel) {
            auto serial_ms = [&](auto&& fn) { fn(0, static_cast<size_t>(0), C_p + C_c); };
            factorize(hm, diag_full, diag_single_c,
                      std::forward<StageParFn>(run_stage_parallel),
                      std::forward<ParentParFn>(run_parent_parallel),
                      std::forward<ChildParFn>(run_child_parallel),
                      serial_ms);
        }

        // Backward-compatible 2-callback overload (when !use_child_thomas)
        template <typename StageParFn, typename ParentParFn>
        void factorize(const HierParentMap& hm,
                       const std::vector<float>& diag_full,
                       const std::vector<float>& diag_single_c,
                       StageParFn&& run_stage_parallel,
                       ParentParFn&& run_parent_parallel) {
            auto serial_child = [&](auto&& fn) { fn(0, static_cast<size_t>(0), C_c); };
            auto serial_ms    = [&](auto&& fn) { fn(0, static_cast<size_t>(0), C_p + C_c); };
            factorize(hm, diag_full, diag_single_c,
                      std::forward<StageParFn>(run_stage_parallel),
                      std::forward<ParentParFn>(run_parent_parallel),
                      serial_child, serial_ms);
        }

        // Apply z = M^{-1} r (3-pass strict SPD congruence: Q -> block_diag(T_p^{-1}, T_c^{-1}) -> Q^T)
        template <typename StageParFn, typename ParentParFn, typename ChildParFn, typename ElemParFn>
        void apply(const HierParentMap& hm,
                   const std::vector<float>& r_vec,
                   std::vector<float>& z_vec,
                   StageParFn&& run_stage_parallel,
                   ParentParFn&& run_parent_parallel,
                   ChildParFn&& run_child_parallel,
                   ElemParFn&& run_ms_elem_parallel) const {
            const size_t active_len = C_p + C_c;
            if (C_p == 0u) {
                if (!use_child_thomas) {
                    run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                        const size_t off0 = static_cast<size_t>(s0) * stride;
                        const size_t off1 = static_cast<size_t>(s1) * stride;
                        for (size_t i = off0; i < off1; ++i) {
                            z_vec[i] = diag_inv[i] * r_vec[i];
                        }
                    });
                } else {
                    run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                        for (int st = s0; st < s1; ++st) {
                            const float* rs = r_vec.data() + static_cast<size_t>(st) * stride;
                            const float* di = diag_inv.data() + static_cast<size_t>(st) * stride;
                            float* zs       = z_vec.data() + static_cast<size_t>(st) * stride;
                            for (size_t j = C_c; j < stride; ++j) {
                                zs[j] = di[j] * rs[j];
                            }
                        }
                    });
                    run_child_parallel([&](int /*tid*/, size_t c0, size_t c1) {
                        constexpr size_t kChunk = 4096u;
                        for (size_t cb = c0; cb < c1; cb += kChunk) {
                            const size_t len = std::min(kChunk, c1 - cb);
                            const float* lec_p = le_c_vec.data() + cb;
                            for (int par = 0; par < 2; ++par) {
                                if (par >= n_stages) continue;
                                {
                                    const float* r0 = r_vec.data() + static_cast<size_t>(par) * stride + cb;
                                    float* z0       = z_vec.data() + static_cast<size_t>(par) * stride + cb;
                                    std::copy(r0, r0 + len, z0);
                                }
                                int last_st = par;
                                for (int st = par + 2; st < n_stages; st += 2) {
                                    const float* rs       = r_vec.data() + static_cast<size_t>(st) * stride + cb;
                                    const float* z_prev   = z_vec.data() + static_cast<size_t>(st - 2) * stride + cb;
                                    const float* inv_prev = thomas_inv_dc.data() + static_cast<size_t>(st - 2) * C_c + cb;
                                    float* zs             = z_vec.data() + static_cast<size_t>(st) * stride + cb;
                                    for (size_t k = 0; k < len; ++k) {
                                        zs[k] = rs[k] + (lec_p[k] * inv_prev[k]) * z_prev[k];
                                    }
                                    last_st = st;
                                }
                                {
                                    const float* inv_last = thomas_inv_dc.data() + static_cast<size_t>(last_st) * C_c + cb;
                                    float* z_last         = z_vec.data() + static_cast<size_t>(last_st) * stride + cb;
                                    for (size_t k = 0; k < len; ++k) z_last[k] *= inv_last[k];
                                }
                                for (int st = last_st - 2; st >= par; st -= 2) {
                                    const float* z_next = z_vec.data() + static_cast<size_t>(st + 2) * stride + cb;
                                    const float* inv_s  = thomas_inv_dc.data() + static_cast<size_t>(st) * C_c + cb;
                                    float* zs           = z_vec.data() + static_cast<size_t>(st) * stride + cb;
                                    for (size_t k = 0; k < len; ++k) {
                                        zs[k] = (zs[k] + lec_p[k] * z_next[k]) * inv_s[k];
                                    }
                                }
                            }
                        }
                    });
                }
            } else {
                // Pass 1 (stage parallel): y_p = r_p - B^T D_c^{-1} r_c, plus bias/surplus
                run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                    for (int st = s0; st < s1; ++st) {
                        const float* rs = r_vec.data() + static_cast<size_t>(st) * stride;
                        const float* di = diag_inv.data() + static_cast<size_t>(st) * stride;
                        const float* bs = b_pc.data() + static_cast<size_t>(st) * C_c;
                        float* zs       = z_vec.data() + static_cast<size_t>(st) * stride;

                        for (size_t p = 0u; p < C_p; ++p) {
                            float yp = rs[p];
                            const uint32_t c0 = hm.p_child_off[p];
                            const uint32_t c1 = hm.p_child_off[p + 1u];
                            for (uint32_t k = c0; k < c1; ++k) {
                                const uint32_t cid = hm.p_child_ids[k];
                                const float bval = bs[cid];
                                if (bval != 0.0f) {
                                    yp -= bval * di[C_p + cid] * rs[C_p + cid];
                                }
                            }
                            zs[p] = use_thomas ? yp : (di[p] * yp);
                        }
                        for (size_t j = active_len; j < stride; ++j) {
                            zs[j] = di[j] * rs[j];
                        }
                    }
                });

                // Pass 2a (parent parallel): solve T_p z_p = y_p via even/odd Thomas (stage-major + L2-tiled in-place)
                if (use_thomas) {
                    run_parent_parallel([&](int /*tid*/, size_t p0, size_t p1) {
                        constexpr size_t kChunk = 4096u;
                        for (size_t pb = p0; pb < p1; pb += kChunk) {
                            const size_t len = std::min(kChunk, p1 - pb);
                            for (int par = 0; par < 2; ++par) {
                                if (par >= n_stages) continue;
                                int last_st = par;
                                for (int st = par + 2; st < n_stages; st += 2) {
                                    const float* z_prev   = z_vec.data() + static_cast<size_t>(st - 2) * stride + pb;
                                    const float* inv_prev = thomas_inv_d.data() + static_cast<size_t>(st - 2) * C_p + pb;
                                    float* zs             = z_vec.data() + static_cast<size_t>(st) * stride + pb;
                                    for (size_t k = 0; k < len; ++k) {
                                        zs[k] += (le_p * inv_prev[k]) * z_prev[k];
                                    }
                                    last_st = st;
                                }
                                {
                                    const float* inv_last = thomas_inv_d.data() + static_cast<size_t>(last_st) * C_p + pb;
                                    float* z_last         = z_vec.data() + static_cast<size_t>(last_st) * stride + pb;
                                    for (size_t k = 0; k < len; ++k) z_last[k] *= inv_last[k];
                                }
                                for (int st = last_st - 2; st >= par; st -= 2) {
                                    const float* z_next = z_vec.data() + static_cast<size_t>(st + 2) * stride + pb;
                                    const float* inv_s  = thomas_inv_d.data() + static_cast<size_t>(st) * C_p + pb;
                                    float* zs           = z_vec.data() + static_cast<size_t>(st) * stride + pb;
                                    for (size_t k = 0; k < len; ++k) {
                                        zs[k] = (zs[k] + le_p * z_next[k]) * inv_s[k];
                                    }
                                }
                            }
                        }
                    });
                }

                // Pass 2b (child parallel): solve T_c u_c = r_c via even/odd Thomas (stage-major + L2-tiled in-place)
                if (use_child_thomas) {
                    run_child_parallel([&](int /*tid*/, size_t c0, size_t c1) {
                        constexpr size_t kChunk = 4096u;
                        for (size_t cb = c0; cb < c1; cb += kChunk) {
                            const size_t len = std::min(kChunk, c1 - cb);
                            const float* lec_p = le_c_vec.data() + cb;
                            for (int par = 0; par < 2; ++par) {
                                if (par >= n_stages) continue;
                                {
                                    const float* r0 = r_vec.data() + static_cast<size_t>(par) * stride + C_p + cb;
                                    float* z0       = z_vec.data() + static_cast<size_t>(par) * stride + C_p + cb;
                                    std::copy(r0, r0 + len, z0);
                                }
                                int last_st = par;
                                for (int st = par + 2; st < n_stages; st += 2) {
                                    const float* rs       = r_vec.data() + static_cast<size_t>(st) * stride + C_p + cb;
                                    const float* z_prev   = z_vec.data() + static_cast<size_t>(st - 2) * stride + C_p + cb;
                                    const float* inv_prev = thomas_inv_dc.data() + static_cast<size_t>(st - 2) * C_c + cb;
                                    float* zs             = z_vec.data() + static_cast<size_t>(st) * stride + C_p + cb;
                                    for (size_t k = 0; k < len; ++k) {
                                        zs[k] = rs[k] + (lec_p[k] * inv_prev[k]) * z_prev[k];
                                    }
                                    last_st = st;
                                }
                                {
                                    const float* inv_last = thomas_inv_dc.data() + static_cast<size_t>(last_st) * C_c + cb;
                                    float* z_last         = z_vec.data() + static_cast<size_t>(last_st) * stride + C_p + cb;
                                    for (size_t k = 0; k < len; ++k) z_last[k] *= inv_last[k];
                                }
                                for (int st = last_st - 2; st >= par; st -= 2) {
                                    const float* z_next = z_vec.data() + static_cast<size_t>(st + 2) * stride + C_p + cb;
                                    const float* inv_s  = thomas_inv_dc.data() + static_cast<size_t>(st) * C_c + cb;
                                    float* zs           = z_vec.data() + static_cast<size_t>(st) * stride + C_p + cb;
                                    for (size_t k = 0; k < len; ++k) {
                                        zs[k] = (zs[k] + lec_p[k] * z_next[k]) * inv_s[k];
                                    }
                                }
                            }
                        }
                    });
                }

                // Pass 3 (stage parallel): z_c = u_c - D_c^{-1} B z_p
                run_stage_parallel([&](int /*tid*/, int s0, int s1) {
                    for (int st = s0; st < s1; ++st) {
                        const float* rs = r_vec.data() + static_cast<size_t>(st) * stride;
                        const float* di = diag_inv.data() + static_cast<size_t>(st) * stride;
                        const float* bs = b_pc.data() + static_cast<size_t>(st) * C_c;
                        float* zs       = z_vec.data() + static_cast<size_t>(st) * stride;

                        if (use_child_thomas) {
                            for (size_t c = 0u; c < C_c; ++c) {
                                const uint16_t pid = hm.child_to_parent[c];
                                if (pid != HierParentMap::kNoParent) {
                                    zs[C_p + c] -= di[C_p + c] * bs[c] * zs[pid];
                                }
                            }
                        } else {
                            for (size_t c = 0u; c < C_c; ++c) {
                                const uint16_t pid = hm.child_to_parent[c];
                                float rc = rs[C_p + c];
                                if (pid != HierParentMap::kNoParent) {
                                    rc -= bs[c] * zs[pid];
                                }
                                zs[C_p + c] = di[C_p + c] * rc;
                            }
                        }
                    }
                });
            }

            // Coarse-6 & Global-1 blocks: diagonal SPD apply
            if (total_blocks > n_stages) {
                run_ms_elem_parallel([&](int /*tid*/, size_t j0, size_t j1) {
                    for (int blk = n_stages; blk < total_blocks; ++blk) {
                        const float* rs = r_vec.data() + static_cast<size_t>(blk) * stride;
                        const float* di = diag_inv.data() + static_cast<size_t>(blk) * stride;
                        float* zs       = z_vec.data() + static_cast<size_t>(blk) * stride;
                        for (size_t j = j0; j < j1; ++j) {
                            zs[j] = di[j] * rs[j];
                        }
                    }
                });
                for (int blk = n_stages; blk < total_blocks; ++blk) {
                    float* zs = z_vec.data() + static_cast<size_t>(blk) * stride;
                    for (size_t j = active_len; j < stride; ++j) {
                        zs[j] = 0.0f;
                    }
                }
            }
        }

        // Backward-compatible 3-callback overload
        template <typename StageParFn, typename ParentParFn, typename ChildParFn>
        void apply(const HierParentMap& hm,
                   const std::vector<float>& r_vec,
                   std::vector<float>& z_vec,
                   StageParFn&& run_stage_parallel,
                   ParentParFn&& run_parent_parallel,
                   ChildParFn&& run_child_parallel) const {
            auto serial_ms = [&](auto&& fn) { fn(0, static_cast<size_t>(0), C_p + C_c); };
            apply(hm, r_vec, z_vec,
                  std::forward<StageParFn>(run_stage_parallel),
                  std::forward<ParentParFn>(run_parent_parallel),
                  std::forward<ChildParFn>(run_child_parallel),
                  serial_ms);
        }

        // Backward-compatible 2-callback overload
        template <typename StageParFn, typename ParentParFn>
        void apply(const HierParentMap& hm,
                   const std::vector<float>& r_vec,
                   std::vector<float>& z_vec,
                   StageParFn&& run_stage_parallel,
                   ParentParFn&& run_parent_parallel) const {
            auto serial_child = [&](auto&& fn) { fn(0, static_cast<size_t>(0), C_c); };
            auto serial_ms    = [&](auto&& fn) { fn(0, static_cast<size_t>(0), C_p + C_c); };
            apply(hm, r_vec, z_vec,
                  std::forward<StageParFn>(run_stage_parallel),
                  std::forward<ParentParFn>(run_parent_parallel),
                  serial_child, serial_ms);
        }
    };

    P2CorePipelineReport train_from_ring_v2(const MmapRingBufferV2& ring,
                                            const std::string& out_path,
                                            const P2CoreTrainConfig& cfg_in,
                                            const MmapRingBufferV2* extra_ring = nullptr,
                                            const MmapRingBufferV2* dag_ring = nullptr,
                                            const MmapRingBufferV2* extra_ring2 = nullptr,
                                            const MmapRingBufferV2* extra_ring3 = nullptr,
                                            const MmapRingBufferV2* extra_ring4 = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        P2CorePipelineReport rep{};
        P2CoreTrainConfig cfg = cfg_in;
        if (cfg.use_pcg) {
            std::fprintf(stderr, "Warning: --pcg solver removed in E53-Prep; falling back to AdamW.\n");
            cfg.use_pcg = false;
        }

        const uint64_t N1 = ring.size();
        const uint64_t N2 = (extra_ring != nullptr) ? extra_ring->size() : 0ULL;
        const uint64_t start2 = (N2 > 0ULL && cfg.extra_tail_window > 0ULL && N2 > cfg.extra_tail_window)
            ? (N2 - cfg.extra_tail_window) : 0ULL;
        const uint64_t N2_eff = (N2 > start2) ? (N2 - start2) : 0ULL;
        const uint64_t N12 = N1 + N2_eff;

        const uint64_t N2b = (extra_ring2 != nullptr) ? extra_ring2->size() : 0ULL;
        const uint64_t start2b = (N2b > 0ULL && cfg.extra2_tail_window > 0ULL && N2b > cfg.extra2_tail_window)
            ? (N2b - cfg.extra2_tail_window) : 0ULL;
        const uint64_t N2b_eff = (N2b > start2b) ? (N2b - start2b) : 0ULL;
        const uint64_t N123 = N12 + N2b_eff;

        const uint64_t N2c = (extra_ring3 != nullptr) ? extra_ring3->size() : 0ULL;
        const uint64_t start2c = (N2c > 0ULL && cfg.extra3_tail_window > 0ULL && N2c > cfg.extra3_tail_window)
            ? (N2c - cfg.extra3_tail_window) : 0ULL;
        const uint64_t N2c_eff = (N2c > start2c) ? (N2c - start2c) : 0ULL;
        const uint64_t N1234 = N123 + N2c_eff;

        const uint64_t N2d = (extra_ring4 != nullptr) ? extra_ring4->size() : 0ULL;
        const uint64_t start2d = (N2d > 0ULL && cfg.extra4_tail_window > 0ULL && N2d > cfg.extra4_tail_window)
            ? (N2d - cfg.extra4_tail_window) : 0ULL;
        const uint64_t N2d_eff = (N2d > start2d) ? (N2d - start2d) : 0ULL;
        const uint64_t N12345 = N1234 + N2d_eff;

        const uint64_t N3 = (dag_ring != nullptr) ? dag_ring->size() : 0ULL;
        const uint64_t total_n = N12345 + N3;
        if (total_n < 16ULL) return rep;

        auto at_merged = [&](uint64_t gidx) -> const Sample32& {
            if (gidx < N1)     return ring.at_logical(gidx);
            if (gidx < N12)    return extra_ring->at_logical(start2 + (gidx - N1));
            if (gidx < N123)   return extra_ring2->at_logical(start2b + (gidx - N12));
            if (gidx < N1234)  return extra_ring3->at_logical(start2c + (gidx - N123));
            if (gidx < N12345) return extra_ring4->at_logical(start2d + (gidx - N1234));
            return dag_ring->at_logical(gidx - N12345);
        };
        auto ownership_at_merged = [&](uint64_t gidx) noexcept -> Ownership16 {
            if (gidx < N1)     return ring.ownership_at_logical(gidx);
            if (gidx < N12)    return extra_ring->ownership_at_logical(start2 + (gidx - N1));
            if (gidx < N123)   return extra_ring2->ownership_at_logical(start2b + (gidx - N12));
            if (gidx < N1234)  return extra_ring3->ownership_at_logical(start2c + (gidx - N123));
            if (gidx < N12345) return extra_ring4->ownership_at_logical(start2d + (gidx - N1234));
            return dag_ring->ownership_at_logical(gidx - N12345);
        };
        auto is_extra_idx = [&](uint64_t gidx) noexcept -> bool {
            return gidx >= N1 && gidx < N12;
        };
        auto is_extra2_idx = [&](uint64_t gidx) noexcept -> bool {
            return gidx >= N12 && gidx < N123;
        };
        auto is_extra3_idx = [&](uint64_t gidx) noexcept -> bool {
            return gidx >= N123 && gidx < N1234;
        };
        auto is_extra4_idx = [&](uint64_t gidx) noexcept -> bool {
            return gidx >= N1234 && gidx < N12345;
        };
        auto is_dag_idx = [&](uint64_t gidx) noexcept -> bool {
            return gidx >= N12345;
        };

        // Build P2-HPF parent projection tables for all 9/10-cell pattern types (types 0..6):
        //   0: Edge+2X       (10c) -> parent 8c (cells 0..7, 6561 states)
        //   1: Edge+2C       (10c) -> parent 8c (cells 0..7, 6561 states)
        //   2: Corner3x3      (9c) -> parent 7c (cells 0..6, 2187 states)
        //   3: Corner3x3+Diag(10c) -> parent 8c (cells 0..7, 6561 states)
        //   4: Corner2x5     (10c) -> parent 8c (cells 0,1,2,3,5,6,7,8, 6561 states)
        //   5: Corner10_tri  (10c) -> parent 8c (cells 0..7, 6561 states)
        //   6: Inner3x3       (9c) -> parent 7c (cells 0..6, 2187 states)
        const auto& tbl = EvalT::tables();
        struct ParentMap {
            uint32_t total_parent_states = 0;
            std::array<uint32_t, kNumTypes> type_p_off{};
            std::array<uint32_t, kNumTypes> type_p_cnt{};
            std::array<uint8_t,  kNumTypes> type_has_p{};
            std::array<std::vector<uint16_t>, kNumTypes> proj; // child state -> local parent state
            std::array<uint32_t, kNumPatterns> pat_p_off{};
            std::array<uint8_t,  kNumPatterns> pat_has_p{};
            std::array<uint8_t,  kNumPatterns> pat_tid{};
        };
        ParentMap pmap{};
        {
            uint32_t pow3[11];
            pow3[0] = 1u;
            for (int i = 1; i <= 10; ++i) pow3[i] = pow3[i - 1] * 3u;

            uint32_t p_cur = 0u;
            for (int tid = 0; tid < kNumTypes; ++tid) {
                const auto& ts = tbl.types[static_cast<size_t>(tid)];
                if (ts.num_cells >= 9) {
                    pmap.type_has_p[static_cast<size_t>(tid)] = 1u;
                    pmap.type_p_off[static_cast<size_t>(tid)] = p_cur;
                    constexpr int pk = 8; // E15-A: all 9c/10c types project to D4-symmetric 8-cell parents
                    const uint32_t psc = pow3[pk];
                    pmap.type_p_cnt[static_cast<size_t>(tid)] = psc;
                    p_cur += psc;

                    const auto keep_pos = parent_keep_pos(tid);
                    auto& pr = pmap.proj[static_cast<size_t>(tid)];
                    pr.resize(ts.state_count);
                    uint8_t digs[10]{};
                    for (uint32_t s = 0; s < ts.state_count; ++s) {
                        uint32_t tmp = s;
                        for (int i = 0; i < ts.num_cells; ++i) {
                            digs[i] = static_cast<uint8_t>(tmp % 3u);
                            tmp /= 3u;
                        }
                        uint32_t ps = 0u;
                        for (int i = 0; i < pk; ++i) {
                            ps += static_cast<uint32_t>(digs[keep_pos[static_cast<size_t>(i)]]) * pow3[i];
                        }
                        pr[s] = static_cast<uint16_t>(ps);
                    }
                }
            }
            pmap.total_parent_states = p_cur;
            for (int p = 0; p < kNumPatterns; ++p) {
                const uint8_t tid = tbl.pats[static_cast<size_t>(p)].type_id;
                pmap.pat_tid[static_cast<size_t>(p)]   = tid;
                pmap.pat_has_p[static_cast<size_t>(p)] = pmap.type_has_p[tid];
                pmap.pat_p_off[static_cast<size_t>(p)] = pmap.type_p_off[tid];
            }
        }

        // Deterministic 95/5 split respecting Sample32 pair boundaries (even/odd slots)
        // Uses ring write-order index only (no gen_id inversion / no 3x duplication).
        std::vector<uint64_t> train_idx;
        std::vector<uint64_t> recent_idx;
        std::vector<uint64_t> old_idx;
        std::vector<uint64_t> val_idx;
        std::vector<uint64_t> train_pairs; // even slot index of valid Sample32 pairs
        std::vector<uint64_t> val_pairs;
        train_idx.reserve(static_cast<size_t>(total_n));
        val_idx.reserve(static_cast<size_t>(total_n / 18 + 64));

        const int n_stages = (cfg.num_stages == 60) ? 60 : EvalT::kDefaultStages;
        const bool is_60   = (n_stages == 60);
        auto stage_of = [is_60](int ply) noexcept -> int {
            return is_60 ? std::clamp(ply, 0, 59) : EvalT::stage_for_ply(ply);
        };
        auto mid22_of = [is_60](int st_id) noexcept -> int {
            return is_60 ? EvalT::stage_for_ply(st_id) : st_id;
        };
        auto coarse_of_st = [&](int st_id) noexcept -> int {
            return detail::coarse_of(mid22_of(st_id));
        };

        auto loss_grad_scalar = [&](int st_id, float pred, float target) noexcept -> float {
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
        };

        const uint64_t recent_start = (cfg.recent_window > 0 && N12345 > cfg.recent_window)
            ? (N12345 - cfg.recent_window) : 0ULL;

        for (uint64_t i = 0; i < total_n; ++i) {
            const Sample32& s = at_merged(i);
            if (s.weight_q8 == 0u || (s.P == 0ULL && s.O == 0ULL)) continue;
            const bool from_extra  = is_extra_idx(i);
            const bool from_extra2 = is_extra2_idx(i);
            const bool from_extra3 = is_extra3_idx(i);
            const bool from_extra4 = is_extra4_idx(i);
            const bool from_dag    = is_dag_idx(i);
            const uint64_t phys = from_dag
                ? dag_ring->logical_to_physical(i - N12345)
                : (from_extra4
                    ? extra_ring4->logical_to_physical(start2d + (i - N1234))
                    : (from_extra3
                        ? extra_ring3->logical_to_physical(start2c + (i - N123))
                        : (from_extra2
                            ? extra_ring2->logical_to_physical(start2b + (i - N12))
                            : (from_extra
                                ? extra_ring->logical_to_physical(start2 + (i - N1))
                                : ring.logical_to_physical(i)))));
            const uint64_t ring_base = from_dag ? N12345 : (from_extra4 ? N1234 : (from_extra3 ? N123 : (from_extra2 ? N12 : (from_extra ? N1 : 0ULL))));
            const uint64_t ring_end  = from_dag ? total_n : (from_extra4 ? N12345 : (from_extra3 ? N1234 : (from_extra2 ? N123 : (from_extra ? N12 : N1))));
            const bool has_prev_in_ring = (i > ring_base);
            const bool has_next_in_ring = (i + 1ULL < ring_end);

            uint64_t split_P = s.P;
            uint64_t split_O = s.O;
            if (((phys & 1ULL) == 1ULL) && has_prev_in_ring &&
                ((s.flags & S32_PAIR_SECOND) != 0u) && s.pair_salt != 0u) {
                const Sample32& sp = at_merged(i - 1ULL);
                if (((sp.flags & S32_PAIR_FIRST) != 0u) &&
                    sp.weight_q8 > 0u && sp.pair_salt == s.pair_salt &&
                    sp.ply == s.ply && std::abs(static_cast<int>(sp.root_q_q8) - static_cast<int>(s.root_q_q8)) >= 256) {
                    split_P = sp.P;
                    split_O = sp.O;
                }
            }

            const uint64_t h = hash_board_d4_canonical(split_P, split_O);
            const int ts_bk = sample_ts_bound_kind(s);
            const bool is_val = (from_dag || ts_bk == 1 || ts_bk == -1) ? false : ((h % 20ULL) == 0ULL);
            const bool replace_by_dag = (!from_dag && N3 > 0ULL && cfg.dag_replace_ply > 0 &&
                                         static_cast<int>(s.ply) < cfg.dag_replace_ply);
            const bool skip_single = (from_extra && cfg.extra_skip_d4_leaves && ((s.flags & S32_IS_LEAF_RESEARCH) != 0u)) ||
                                     (from_extra2 && cfg.extra2_skip_d4_leaves && ((s.flags & S32_IS_LEAF_RESEARCH) != 0u)) ||
                                     (from_extra3 && cfg.extra3_skip_d4_leaves && ((s.flags & S32_IS_LEAF_RESEARCH) != 0u)) ||
                                     (from_extra4 && cfg.extra4_skip_d4_leaves && ((s.flags & S32_IS_LEAF_RESEARCH) != 0u)) ||
                                     (!is_val && replace_by_dag);
            if (!skip_single) {
                if (ownership_at_merged(i).valid()) ++rep.own_sample_count;
                if (is_val) {
                    val_idx.push_back(i);
                } else {
                    train_idx.push_back(i);
                    if (!from_dag && i >= recent_start) recent_idx.push_back(i);
                    else                                old_idx.push_back(i);
                }
            }
            // Detect valid Sample32Pair at even physical index within its own logical ring (never cross write_pos or ring boundary)
            const bool is_pair_head = ((phys & 1ULL) == 0ULL) && has_next_in_ring &&
                                      ((s.flags & S32_PAIR_FIRST) != 0u) && s.pair_salt != 0u;
            if (is_pair_head) {
                const Sample32& s2 = at_merged(i + 1ULL);
                if (((s2.flags & S32_PAIR_SECOND) != 0u) &&
                    s2.weight_q8 > 0u && s2.pair_salt == s.pair_salt &&
                    s.ply == s2.ply && std::abs(static_cast<int>(s.root_q_q8) - static_cast<int>(s2.root_q_q8)) >= 256) {
                    if (is_val) val_pairs.push_back(i);
                    else if (!replace_by_dag) train_pairs.push_back(i);
                }
            }
        }
        std::printf("TrainP2CoreData: primary=%llu extra=%llu (skip_d4=%d extra_w=%.2f) extra2=%llu (skip_d4=%d extra2_w=%.2f) extra3=%llu (skip_d4=%d extra3_w=%.2f) extra4=%llu (skip_d4=%d extra4_w=%.2f no_kd=%d) dag=%llu (dag_w=%.2f replace_ply=%d) train=%llu val=%llu pairs=%llu own=%llu\n",
                    static_cast<unsigned long long>(N1),
                    static_cast<unsigned long long>(N2_eff),
                    cfg.extra_skip_d4_leaves ? 1 : 0,
                    static_cast<double>(cfg.extra_weight),
                    static_cast<unsigned long long>(N2b_eff),
                    cfg.extra2_skip_d4_leaves ? 1 : 0,
                    static_cast<double>(cfg.extra2_weight),
                    static_cast<unsigned long long>(N2c_eff),
                    cfg.extra3_skip_d4_leaves ? 1 : 0,
                    static_cast<double>(cfg.extra3_weight),
                    static_cast<unsigned long long>(N2d_eff),
                    cfg.extra4_skip_d4_leaves ? 1 : 0,
                    static_cast<double>(cfg.extra4_weight),
                    cfg.extra4_skip_distill ? 1 : 0,
                    static_cast<unsigned long long>(N3),
                    static_cast<double>(cfg.dag_weight),
                    cfg.dag_replace_ply,
                    static_cast<unsigned long long>(train_idx.size()),
                    static_cast<unsigned long long>(val_idx.size()),
                    static_cast<unsigned long long>(train_pairs.size() + val_pairs.size()),
                    static_cast<unsigned long long>(rep.own_sample_count));
        if (train_idx.empty() || val_idx.empty()) return rep;
        rep.train_count = train_idx.size();
        rep.val_count   = val_idx.size();

        // Float32 parameters + AdamW moments per stage
        const uint32_t P_STATES = pmap.total_parent_states;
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

        std::vector<StageFP32> stages;
        stages.reserve(static_cast<size_t>(n_stages));
        for (int st = 0; st < n_stages; ++st) stages.emplace_back(P_STATES, !cfg.use_pcg);

        // Zero-inference-overhead Global-1 + Coarse-6 (+ Mid-22 when 60st) cross-stage residual levels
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
        ResidualLevel glob_lvl(P_STATES, !cfg.use_pcg);
        std::vector<ResidualLevel> c6_lvls;
        if (!cfg.use_pcg) {
            c6_lvls.reserve(kNumCoarse);
            for (int c = 0; c < kNumCoarse; ++c) c6_lvls.emplace_back(P_STATES, true);
        }
        std::vector<ResidualLevel> mid22_lvls;
        if (!cfg.use_pcg && is_60) {
            mid22_lvls.reserve(EvalT::kDefaultStages);
            for (int m = 0; m < EvalT::kDefaultStages; ++m) mid22_lvls.emplace_back(P_STATES, true);
        }
        bool hier_folded = cfg.use_pcg;

        auto forward_hpf_linear = [&](int st_id, const uint16_t eff[kNumPatterns],
                                      float g_out[kNumGroups], int disc_p = 0,
                                      uint8_t par_idx = 0u, uint8_t pot_idx = 32u,
                                      uint8_t stab_idx = 16u) noexcept -> float {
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
        };

        auto forward_nl = [&](const StageFP32& st, const float g_in[kNumGroups],
                              float a_out[kNlHidden], float s_out[kNlHidden]) noexcept -> float {
            float x[kNumGroups];
            for (int k = 0; k < kNumGroups; ++k) x[k] = std::clamp(g_in[k], -31.875f, 31.875f);
            float nl = 0.0f;
            for (int j = 0; j < kNlHidden; ++j) {
                float z = st.nl_b1[j];
                for (int k = 0; k < kNumGroups; ++k) z += st.nl_w1[j][k] * x[k];
                const float a = std::clamp(z, 0.0f, 15.875f);
                const float s = 0.5f * a * a;
                a_out[j] = a;
                s_out[j] = s;
                nl += st.nl_w2[j] * s;
            }
            return nl;
        };

        auto compute_qb_features_fp32 = [&](const StageFP32& st, const uint16_t eff[kNumPatterns],
                                            uint8_t pmask, uint8_t disc_p, uint8_t disc_o,
                                            double out_f[kQuadBilinearDim]) noexcept {
            const float* w = st.w.data();
            double e_side[4];
            for (int s = 0; s < 4; ++s) {
                e_side[s] = static_cast<double>(w[tbl.w_off[0  + s] + eff[0  + s]])
                          + static_cast<double>(w[tbl.w_off[4  + s] + eff[4  + s]])
                          + static_cast<double>(w[tbl.w_off[56 + s] + eff[56 + s]]);
            }
            const double d7_main = 0.5 * (static_cast<double>(w[tbl.w_off[48] + eff[48]])
                                        + static_cast<double>(w[tbl.w_off[50] + eff[50]]));
            const double d7_anti = 0.5 * (static_cast<double>(w[tbl.w_off[49] + eff[49]])
                                        + static_cast<double>(w[tbl.w_off[51] + eff[51]]));
            double vc[4], ve[4], vi[4], vp[4];
            for (int q = 0; q < 4; ++q) {
                const int q_prev = (q + 3) & 3;
                const double cv = static_cast<double>(w[tbl.w_off[8  + q]      + eff[8  + q]])
                                + static_cast<double>(w[tbl.w_off[12 + q]      + eff[12 + q]])
                                + static_cast<double>(w[tbl.w_off[16 + q]      + eff[16 + q]])
                                + static_cast<double>(w[tbl.w_off[20 + q_prev] + eff[20 + q_prev]])
                                + static_cast<double>(w[tbl.w_off[24 + q]      + eff[24 + q]]);
                vc[q] = std::clamp(cv, -16.0, 16.0);
                ve[q] = std::clamp(0.5 * (e_side[q] + e_side[q_prev]), -16.0, 16.0);
                vi[q] = std::clamp(static_cast<double>(w[tbl.w_off[28 + q] + eff[28 + q]])
                                   + ((q & 1) ? d7_anti : d7_main), -16.0, 16.0);
                vp[q] = ((pmask >> q) & 1u) ? 1.0 : -1.0;
            }
            const double m_ctx = static_cast<double>(static_cast<int>(disc_p) - static_cast<int>(disc_o)) * 0.0625;
            out_f[0] = 0.25 * (vc[0] * ve[0] + vc[1] * ve[1] + vc[2] * ve[2] + vc[3] * ve[3]);
            out_f[1] = 0.25 * (vc[0] * vi[0] + vc[1] * vi[1] + vc[2] * vi[2] + vc[3] * vi[3]);
            out_f[2] = 0.25 * (ve[0] * vi[0] + ve[1] * vi[1] + ve[2] * vi[2] + ve[3] * vi[3]);
            out_f[3] = 0.25 * (vc[0] * vp[0] + vc[1] * vp[1] + vc[2] * vp[2] + vc[3] * vp[3]);
            out_f[4] = 0.25 * (ve[0] * vp[0] + ve[1] * vp[1] + ve[2] * vp[2] + ve[3] * vp[3]);
            out_f[5] = 0.25 * (vc[0] * vc[1] + vc[1] * vc[2] + vc[2] * vc[3] + vc[3] * vc[0]);
            out_f[6] = 0.50 * (vc[0] * vc[2] + vc[1] * vc[3]);
            out_f[7] = 0.25 * (vc[0] + vc[1] + vc[2] + vc[3]) * m_ctx;
        };

        auto forward_qb_fp32 = [&](const StageFP32& st, const uint16_t eff[kNumPatterns],
                                   uint8_t pmask, uint8_t disc_p, uint8_t disc_o) noexcept -> float {
            double f[kQuadBilinearDim];
            compute_qb_features_fp32(st, eff, pmask, disc_p, disc_o, f);
            double res = 0.0;
            for (int i = 0; i < kQuadBilinearDim; ++i) res += static_cast<double>(st.qb_w[i]) * f[i];
            return static_cast<float>(std::clamp(res, -12.0, 12.0));
        };

        const int n_threads = std::max(1, cfg.num_threads);
        auto trainer_pool = std::make_unique<detail::LocalTrainerPool>(n_threads);

        // Precompute validation features once and reuse across PCG, evaluate_val, Phase 2b, and quant audit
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
        std::vector<ValSampleCache> val_cache(val_idx.size());
        const size_t vp_cache_lim = std::min<size_t>(val_pairs.size(), 20000u);
        std::vector<ValPairCache> val_pair_cache(vp_cache_lim);
        trainer_pool->run([&](int tid) {
            const size_t i0 = (val_idx.size() * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
            const size_t i1 = (val_idx.size() * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
            for (size_t k = i0; k < i1; ++k) {
                const Sample32& s = at_merged(val_idx[k]);
                auto& vc = val_cache[k];
                double target = 0.0;
                (void)compute_p2core_sample_weight_and_target(s, target, cfg.continuous_w_fin);
                const int ply = std::clamp<int>(static_cast<int>(s.ply), 0, EvalT::kNumPlies - 1);
                vc.target = target;
                vc.ply    = static_cast<uint8_t>(ply);
                vc.stage  = static_cast<uint8_t>(stage_of(ply));
                EvalT::extract_indices(s.P, s.O, vc.eff);
                vc.dp   = static_cast<uint8_t>(bb::popcount(s.P));
                vc.do_c = static_cast<uint8_t>(bb::popcount(s.O));
                if constexpr (kHasGlobalFeats) {
                    vc.pmask  = EvalT::quad_parity_mask(s.P, s.O);
                    vc.pot_i  = EvalT::potmob_diff_idx(s.P, s.O);
                    vc.stab_i = EvalT::edge_stab_diff_idx(s.P, s.O);
                } else {
                    vc.pmask = 0u; vc.pot_i = 32u; vc.stab_i = 16u;
                }
                const bool is_close = (std::abs(target) <= 12.0) &&
                                      (s.depth_eff >= 10u || (s.flags & S32_ENDGAME_EXACT) != 0u) &&
                                      ((s.flags & S32_IS_LEAF_RESEARCH) == 0u);
                vc.is_close = is_close ? 1u : 0u;
                if constexpr (EvalT::kPatternVer >= 3) {
                    if (cfg.train_dual_screlu && cfg.ds_exact_mob) {
                        vc.my_mob  = EvalT::mob_idx(bb::get_moves(s.P, s.O));
                        vc.opp_mob = EvalT::mob_idx(bb::get_moves(s.O, s.P));
                    }
                }
            }
            const size_t p0 = (vp_cache_lim * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
            const size_t p1 = (vp_cache_lim * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
            for (size_t i = p0; i < p1; ++i) {
                const Sample32& s1 = at_merged(val_pairs[i]);
                const Sample32& s2 = at_merged(val_pairs[i] + 1ULL);
                auto& vp = val_pair_cache[i];
                const int ply = std::clamp<int>(static_cast<int>(s1.ply), 0, EvalT::kNumPlies - 1);
                vp.stage = static_cast<uint8_t>(stage_of(ply));
                EvalT::extract_indices(s1.P, s1.O, vp.e1);
                EvalT::extract_indices(s2.P, s2.O, vp.e2);
                vp.dp1 = static_cast<uint8_t>(bb::popcount(s1.P));
                vp.do1 = static_cast<uint8_t>(bb::popcount(s1.O));
                vp.dp2 = static_cast<uint8_t>(bb::popcount(s2.P));
                vp.do2 = static_cast<uint8_t>(bb::popcount(s2.O));
                if constexpr (kHasGlobalFeats) {
                    vp.pm1 = EvalT::quad_parity_mask(s1.P, s1.O); vp.po1 = EvalT::potmob_diff_idx(s1.P, s1.O); vp.es1 = EvalT::edge_stab_diff_idx(s1.P, s1.O);
                    vp.pm2 = EvalT::quad_parity_mask(s2.P, s2.O); vp.po2 = EvalT::potmob_diff_idx(s2.P, s2.O); vp.es2 = EvalT::edge_stab_diff_idx(s2.P, s2.O);
                } else {
                    vp.pm1 = vp.pm2 = 0u; vp.po1 = vp.po2 = 32u; vp.es1 = vp.es2 = 16u;
                }
                vp.sg1 = ((s1.flags & S32_ROOT_SIGN_NEG) != 0u) ? int8_t{-1} : int8_t{1};
                vp.sg2 = ((s2.flags & S32_ROOT_SIGN_NEG) != 0u) ? int8_t{-1} : int8_t{1};
                vp.cmp = (s1.root_q_q8 > s2.root_q_q8) ? int8_t{1} : ((s2.root_q_q8 > s1.root_q_q8) ? int8_t{-1} : int8_t{0});
            }
        });

        // Phase E38: In-process 6-band GLS multi-teacher weighting & 4B/pos ensemble target cache
        struct EnsTarget4 {
            int16_t  mean_q8 = 0;
            uint16_t std_q8  = 0xFFFFu; // 0xFFFF = invalid / skipped (ply >= distill_max_ply)
        };
        static_assert(sizeof(EnsTarget4) == 4, "EnsTarget4 must be 4 bytes");
        std::vector<EnsTarget4> ens_cache;
        if constexpr (EvalT::kPatternVer >= 3) {
            if (!cfg.distill_teachers.empty()) {
