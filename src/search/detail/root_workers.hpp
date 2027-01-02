// Responsibility: SearchEngine PV tracing, Lazy SMP worker pool, search_root, and search_root_window.
// Included inside class SearchEngine<Eval>; complete member functions only.

    // Safely trace a principal variation line through tt_ starting from `first_move`.
    DcrLeafInfo trace_pv_leaf(uint64_t root_P, uint64_t root_O, int root_ply,
                              int first_move, int max_steps, int eg_exact_empties) const noexcept {
        if (first_move < 0 || first_move >= 64) return DcrLeafInfo{};
        const uint64_t root_moves = bb::get_moves(root_P, root_O);
        if (((root_moves >> first_move) & 1ULL) == 0ULL) return DcrLeafInfo{};

        const uint64_t fl0 = bb::calc_flip(root_P, root_O, first_move);
        uint64_t cur_P = root_O ^ fl0;
        uint64_t cur_O = root_P ^ fl0 ^ (1ULL << first_move);
        int cur_ply = root_ply + 1;
        int sign = -1;

        for (int step = 1; step < max_steps; ) {
            const int empties = 64 - bb::popcount(cur_P | cur_O);
            if (empties <= 0 || empties <= eg_exact_empties) break;

            uint64_t moves = bb::get_moves(cur_P, cur_O);
            if (moves == 0ULL) {
                if (bb::get_moves(cur_O, cur_P) == 0ULL) break;
                std::swap(cur_P, cur_O);
                sign = -sign;
                moves = bb::get_moves(cur_P, cur_O);
                if (moves == 0ULL) break;
            }

            TTData td{};
            if (!tt_.probe(hash_board(cur_P, cur_O), td)) break;
            if (td.best_move >= 64 || ((moves >> td.best_move) & 1ULL) == 0ULL) break;

            const uint64_t fl = bb::calc_flip(cur_P, cur_O, td.best_move);
            const uint64_t nP = cur_O ^ fl;
            const uint64_t nO = cur_P ^ fl ^ (1ULL << td.best_move);
            cur_P = nP;
            cur_O = nO;
            sign = -sign;
            ++cur_ply;
            ++step;
        }

        if (bb::get_moves(cur_P, cur_O) == 0ULL && bb::get_moves(cur_O, cur_P) != 0ULL) {
            std::swap(cur_P, cur_O);
            sign = -sign;
        }
        return DcrLeafInfo{cur_P, cur_O, cur_ply, sign, true};
    }

    // DCR deep search with optional narrow-window PV2 probe and terminal PV1/PV2 leaf tracing.
    DcrSearchResult search_root_dcr_with_leaves(uint64_t P, uint64_t O, int ply,
                                                const SearchConfig& cfg, bool extract_pv2) {
        const SearchResult r = search(P, O, ply, cfg, nullptr);
        DcrSearchResult out{};
        out.best_move       = r.best_move;
        out.best_score      = r.score;
        out.completed_depth = r.completed_depth;
        out.nodes           = r.nodes;
        out.exact_endgame   = r.exact_endgame;

        if (r.exact_endgame || r.best_move < 0 || r.best_move >= 64) {
            return out;
        }

        const int pv_steps = std::max(1, r.completed_depth);
        out.pv1_leaf = trace_pv_leaf(P, O, ply, r.best_move, pv_steps, cfg.endgame_exact_empties);
        out.has_pv1_leaf = out.pv1_leaf.valid
                        && ((64 - bb::popcount(out.pv1_leaf.P | out.pv1_leaf.O)) > 0)
                        && (out.pv1_leaf.ply < 60);

        if (extract_pv2 && out.has_pv1_leaf && std::abs(r.score) <= 20 * SCORE_UNIT) {
            const uint64_t moves = bb::get_moves(P, O);
            if (bb::popcount(moves) >= 2) {
                const int lo = std::max(-SCORE_MAX, r.score - 768);
                const int hi = std::min(SCORE_MAX, r.score + 1);
                int alpha = lo - 1;
                int pv2_sq = MOVE_NONE;
                int pv2_sc = -SCORE_INF;
                const int c_depth = std::max(0, r.completed_depth - 1);
                const uint8_t mpc_lvl = resolve_midgame_mpc_level(cfg);

                Eval ev = base_eval_;
                ev.reset(P, O);
                detail::ThreadState ts{};
                ts.tid = 0;
                ts.nodes = 0;
                std::atomic<bool> never_stop{false};
                ts.abort = AbortGuard{&never_stop, false, {}, false};
                ts.clear_heuristics();
                ts.cmh_scale_q4 = (cfg.cmh_scale > 0.0f)
                    ? static_cast<int32_t>(std::lround(static_cast<double>(cfg.cmh_scale) * 16.0)) : 0;
                if (cfg.use_corr_hist && main_corr_hist_) {
                    ts.corr_hist = main_corr_hist_.get();
                    ts.corr_scale_q8 = static_cast<int32_t>(std::lround(static_cast<double>(cfg.corr_hist_scale) * 256.0));
                }

                uint64_t rem = moves & ~(1ULL << r.best_move);
                while (rem) {
                    const int sq = bb::ctz(rem);
                    rem &= (rem - 1);
                    const uint64_t fl = bb::calc_flip_unchecked(P, O, sq);
                    const uint64_t cP = O ^ fl;
                    const uint64_t cO = P ^ fl ^ (1ULL << sq);
                    if constexpr (Eval::kIncremental) {
                        ev.make_move(P, O, sq, fl);
                    }
                    int sc = pvs(cP, cO, c_depth, -alpha - 1, -alpha, ply + 1, false, mpc_lvl, cfg, ev, ts);
                    if (std::abs(sc) < SCORE_ABORT) {
                        sc = -sc;
                        if (sc > alpha && sc < hi) {
                            int sc2 = pvs(cP, cO, c_depth, -hi, -alpha, ply + 1, true, mpc_lvl, cfg, ev, ts);
                            if (std::abs(sc2) < SCORE_ABORT) sc = -sc2;
                            else sc = SCORE_ABORT;
                        }
                    }
                    if constexpr (Eval::kIncremental) {
                        ev.unmake_move(P, O, sq, fl);
                    }
                    if (std::abs(sc) >= SCORE_ABORT) break;
                    if (sc > pv2_sc) {
                        pv2_sc = sc;
                        pv2_sq = sq;
                        if (pv2_sc > alpha) {
                            alpha = pv2_sc;
                        }
                        if (alpha >= hi) break;
                    }
                }
                out.nodes += ts.nodes;

                if (pv2_sq != MOVE_NONE) {
                    const int gap = r.score - pv2_sc;
                    if (gap >= 64 && gap <= 768) {
                        DcrLeafInfo l2 = trace_pv_leaf(P, O, ply, pv2_sq, pv_steps, cfg.endgame_exact_empties);
                        if (l2.valid
                            && ((64 - bb::popcount(l2.P | l2.O)) > 0)
                            && (l2.ply < 60)
                            && !(l2.P == out.pv1_leaf.P && l2.O == out.pv1_leaf.O)) {
                            out.has_pv2   = true;
                            out.pv2_move  = pv2_sq;
                            out.pv2_score = pv2_sc;
                            out.pv2_leaf  = l2;
                        }
                    }
                }
            }
        }
        return out;
    }

    // Clean d=4 MPC-OFF re-search (or exact endgame solve when empties <= eg_empties).
    int eval_leaf_d4_mpcoff(uint64_t P, uint64_t O, int ply, int eg_empties, uint64_t& out_nodes) {
        const int empties = 64 - bb::popcount(P | O);
        if (empties == 0) {
            out_nodes += 1ULL;
            return final_disc_diff(P, O) * SCORE_UNIT;
        }
        const uint64_t moves = bb::get_moves(P, O);
        if (moves == 0ULL) {
            if (bb::get_moves(O, P) == 0ULL) {
                out_nodes += 1ULL;
                return final_disc_diff(P, O) * SCORE_UNIT;
            }
            return -eval_leaf_d4_mpcoff(O, P, ply, eg_empties, out_nodes);
        }
        if (empties <= eg_empties) {
            bump_generation();
            int dummy_sq = MOVE_NONE;
            uint64_t eg_nodes = 0;
            const int eg_diff = solve_endgame_nws(P, O, tt_, gen_, dummy_sq, eg_nodes, 0);
            out_nodes += eg_nodes;
            return std::clamp(eg_diff * SCORE_UNIT, -SCORE_MAX, SCORE_MAX);
        }
        SearchConfig lcfg{};
        lcfg.max_depth             = 4;
        lcfg.endgame_exact_empties = eg_empties;
        lcfg.time_limit_ms         = 0;
        lcfg.num_threads           = 1;
        lcfg.mpc_enabled           = false;
        lcfg.mpc_level             = 0;
        const SearchResult lr = search(P, O, std::clamp(ply, 0, 59), lcfg, nullptr);
        out_nodes += lr.nodes;
        return std::clamp(lr.score, -SCORE_MAX, SCORE_MAX);
    }

    // Phase E19-B: Configurable-depth leaf re-evaluation (MPC-off when mpc_t <= 0,
    // or MPC at mpc_t > 0; exact endgame solve with EGMO when empties <= eg_empties).
    int eval_leaf_depth_mpcoff(uint64_t P, uint64_t O, int ply, int depth, int eg_empties,
                               uint64_t& out_nodes, float mpc_t = 0.0f) {
        const int empties = 64 - bb::popcount(P | O);
        if (empties == 0) {
            out_nodes += 1ULL;
            return final_disc_diff(P, O) * SCORE_UNIT;
        }
        const uint64_t moves = bb::get_moves(P, O);
        if (moves == 0ULL) {
            if (bb::get_moves(O, P) == 0ULL) {
                out_nodes += 1ULL;
                return final_disc_diff(P, O) * SCORE_UNIT;
            }
            return -eval_leaf_depth_mpcoff(O, P, ply, depth, eg_empties, out_nodes, mpc_t);
        }
        if (empties <= eg_empties) {
            bump_generation();
            int dummy_sq = MOVE_NONE;
            uint64_t eg_nodes = 0;
            const int eg_diff = solve_endgame_nws(P, O, tt_, gen_, dummy_sq, eg_nodes, 0, mo_eval_.get(), true);
            out_nodes += eg_nodes;
            return std::clamp(eg_diff * SCORE_UNIT, -SCORE_MAX, SCORE_MAX);
        }
        SearchConfig lcfg{};
        lcfg.max_depth             = std::max(1, depth);
        lcfg.endgame_exact_empties = eg_empties;
        lcfg.time_limit_ms         = 0;
        lcfg.num_threads           = 1;
        lcfg.mpc_enabled           = (mpc_ != nullptr && mpc_t > 0.0f);
        lcfg.mpc_t_base            = mpc_t;
        lcfg.mpc_level             = lcfg.mpc_enabled ? MpcTable::midgame_mpc_level_for_t(mpc_t) : 0u;
        lcfg.multi_stage_mpc       = lcfg.mpc_enabled;
        lcfg.disable_lmr           = true;
        const SearchResult lr = search(P, O, std::clamp(ply, 0, 59), lcfg, nullptr);
        out_nodes += lr.nodes;
        return std::clamp(lr.score, -SCORE_MAX, SCORE_MAX);
    }

private:
    [[gnu::noinline]]
    static bool abort_check_slow(const AbortGuard& ab) noexcept {
        if (ab.stop->load(std::memory_order_relaxed)) return true;
        if (ab.is_main && ab.has_deadline && std::chrono::steady_clock::now() >= ab.deadline) {
            ab.stop->store(true, std::memory_order_relaxed);
            return true;
        }
        return false;
    }

    __attribute__((always_inline))
    static inline bool check_abort_fast(const AbortGuard& ab, uint64_t nodes) noexcept {
        return __builtin_expect((nodes & 1023ULL) == 0ULL && ab.stop != nullptr, 0)
            ? abort_check_slow(ab)
            : false;
    }

    __attribute__((always_inline))
    inline bool tt_probe_fast(uint64_t key, TTData& out, bool single_thread) const noexcept {
        return single_thread ? tt_.probe_st(key, out) : tt_.probe(key, out);
    }

    void tt_store_fast(uint64_t key, uint8_t depth, bool is_exact, uint8_t mpc_level,
                       int16_t lo, int16_t hi, uint8_t move, uint8_t gen,
                       bool single_thread, uint8_t cost = 0) noexcept {
        if (single_thread) {
            tt_.store_st(key, depth, is_exact, mpc_level, lo, hi, move, gen, cost);
        } else {
            tt_.store(key, depth, is_exact, mpc_level, lo, hi, move, gen, cost);
        }
    }

    __attribute__((always_inline))
    inline bool pv_tt_probe_fast(uint64_t key, TTData& out, bool single_thread) const noexcept {
        return single_thread ? pv_tt_.probe_st(key, out) : pv_tt_.probe(key, out);
    }

    void pv_tt_store_fast(uint64_t key, uint8_t depth, bool is_exact, uint8_t mpc_level,
                          int16_t lo, int16_t hi, uint8_t move, uint8_t gen,
                          bool single_thread, uint8_t cost = 0) noexcept {
        if (single_thread) {
            pv_tt_.store_st(key, depth, is_exact, mpc_level, lo, hi, move, gen, cost);
        } else {
            pv_tt_.store(key, depth, is_exact, mpc_level, lo, hi, move, gen, cost);
        }
    }

    void ensure_workers(int num_workers) {
        if (static_cast<int>(workers_.size()) == num_workers) return;
        shutdown_pool();
        shutdown_ = false;
        worker_nodes_.assign(static_cast<size_t>(num_workers), 0ULL);
        workers_.reserve(static_cast<size_t>(num_workers));
        for (int w = 0; w < num_workers; ++w) {
            const int tid = w + 1;
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    void shutdown_pool() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(pool_mtx_);
            shutdown_ = true;
            stop_flag_.store(true, std::memory_order_relaxed);
            ++job_epoch_;
        }
        pool_cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
        worker_nodes_.clear();
    }

    bool run_sel_eg_nws(uint64_t P, uint64_t O, int empties, int ply, uint8_t use_lvl,
                        const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                        int& best_move_val, int& score_val, int& completed_depth_val,
                        bool is_main) noexcept {
        const uint64_t root_moves = bb::get_moves(P, O);
        int lo = -64;
        int hi = 64;
        bool have_lo = false;
        bool have_hi = false;
        int step = 2;
        const int guess_disc = std::clamp(floor_div128(score_val), -62, 62);
        const int tid_off = is_main ? 0 : ((ts.tid & 1) ? 2 : -2);
        int test = std::clamp(((guess_disc + tid_off) + 1) & ~1, -62, 64);
        int proven_move = best_move_val;

        while (lo < hi && !stop_flag_.load(std::memory_order_relaxed)) {
            const int test_u = test * SCORE_UNIT;
            int step_move = proven_move;
            const int sc = search_root_window(P, O, empties, test_u - 1, test_u, ply, use_lvl,
                                              cfg, eval, ts, step_move);
            if (std::abs(sc) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                if (is_main) {
                    if (have_lo && proven_move >= 0 && proven_move < 64 &&
                        ((root_moves >> proven_move) & 1ULL) &&
                        lo >= std::min(0, guess_disc)) {
                        best_move_val = proven_move;
                        score_val = std::clamp(lo * SCORE_UNIT, -SCORE_MAX, SCORE_MAX);
                    }
                    stop_flag_.store(true, std::memory_order_relaxed);
                }
                return false;
            }
            if (sc >= test_u) {
                const int new_lo = std::clamp((floor_div128(sc) + 1) & ~1, test, hi);
                lo = std::max(lo, new_lo);
                have_lo = true;
                if (step_move >= 0 && step_move < 64 && ((root_moves >> step_move) & 1ULL)) {
                    proven_move = step_move;
                }
            } else {
                const int sc_even = floor_div128(sc) & ~1;
                const int new_hi = std::clamp(std::min(test - 2, sc_even), lo, test - 2);
                hi = std::min(hi, new_hi);
                have_hi = true;
            }
            if (lo >= hi) break;
            if (have_lo && have_hi) {
                test = lo + (((hi - lo) / 2 + 1) & ~1);
                test = std::clamp(test, lo + 2, hi);
            } else if (have_lo) {
                test = std::min(hi, lo + step);
                step = std::min(step * 2, 16);
            } else {
                test = std::max(lo + 2, hi - step + 2);
                step = std::min(step * 2, 16);
            }
        }
        if (lo < hi) return false;
        if (is_main) {
            if (proven_move >= 0 && proven_move < 64 && ((root_moves >> proven_move) & 1ULL)) {
                best_move_val = proven_move;
            }
            completed_depth_val = empties;
        }
        score_val = std::clamp(lo * SCORE_UNIT, -SCORE_MAX, SCORE_MAX);
        return true;
    }

    bool run_sel_eg_nws_bounded(uint64_t P, uint64_t O, int empties, int ply, uint8_t use_lvl,
                                const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                                int& best_move_val, int& score_val, int& completed_depth_val,
                                bool is_main,
                                int lo_init, int hi_init,
                                bool init_have_lo, bool init_have_hi,
                                int max_probes,
                                bool use_soft_limit,
                                std::chrono::steady_clock::time_point soft_tp) noexcept {
        const uint64_t root_moves = bb::get_moves(P, O);
        int lo = lo_init;
        int hi = hi_init;
        bool have_lo = init_have_lo;
        bool have_hi = init_have_hi;
        int step = 2;
        const int guess_disc = std::clamp(floor_div128(score_val), -62, 62);
        const int tid_off = is_main ? 0 : ((ts.tid & 1) ? 2 : -2);
        int test = 0;
        if (init_have_lo && !init_have_hi) {
            const int raw = (guess_disc >= 4) ? ((guess_disc + 1) & ~1) : 4;
            test = std::clamp(raw + tid_off, std::min(hi, lo + 2), hi);
        } else if (!init_have_lo && init_have_hi) {
            const int raw = (guess_disc <= -2) ? ((guess_disc + 1) & ~1) : -2;
            test = std::clamp(raw + tid_off, std::min(hi, lo + 2), hi);
        } else {
            test = std::clamp(((guess_disc + tid_off) + 1) & ~1, std::min(hi, lo + 2), hi);
        }
        int proven_move = best_move_val;
        int probes_done = 0;
        bool stopped_cleanly = false;

        while (lo < hi && !stop_flag_.load(std::memory_order_relaxed)) {
            if (probes_done > 0) {
                if ((max_probes > 0 && probes_done >= max_probes) ||
                    (use_soft_limit && std::chrono::steady_clock::now() >= soft_tp)) {
                    stopped_cleanly = true;
                    break;
                }
            }
            const int test_u = test * SCORE_UNIT;
            int step_move = proven_move;
            const int sc = search_root_window(P, O, empties, test_u - 1, test_u, ply, use_lvl,
                                              cfg, eval, ts, step_move);
            ++probes_done;
            if (std::abs(sc) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                if (is_main) {
                    if (have_lo && proven_move >= 0 && proven_move < 64 &&
                        ((root_moves >> proven_move) & 1ULL) &&
                        lo >= std::min(0, guess_disc)) {
                        best_move_val = proven_move;
                        score_val = std::clamp(lo * SCORE_UNIT, -SCORE_MAX, SCORE_MAX);
                    }
                    stop_flag_.store(true, std::memory_order_relaxed);
                }
                return false;
            }
            if (sc >= test_u) {
                const int new_lo = std::clamp((floor_div128(sc) + 1) & ~1, test, hi);
                lo = std::max(lo, new_lo);
                have_lo = true;
                if (step_move >= 0 && step_move < 64 && ((root_moves >> step_move) & 1ULL)) {
                    proven_move = step_move;
                }
            } else {
                const int sc_even = floor_div128(sc) & ~1;
                const int new_hi = std::clamp(std::min(test - 2, sc_even), lo, test - 2);
                hi = std::min(hi, new_hi);
                have_hi = true;
            }
            if (lo >= hi) break;
            if (have_lo && have_hi) {
                test = lo + (((hi - lo) / 2 + 1) & ~1);
                test = std::clamp(test, lo + 2, hi);
            } else if (have_lo) {
                test = std::min(hi, lo + step);
                step = std::min(step * 2, 16);
            } else {
                test = std::max(lo + 2, hi - step + 2);
                step = std::min(step * 2, 16);
            }
        }
        if (stopped_cleanly) {
            if (is_main && have_lo && proven_move >= 0 && proven_move < 64 &&
                ((root_moves >> proven_move) & 1ULL)) {
                best_move_val = proven_move;
                score_val = std::clamp(lo * SCORE_UNIT, -SCORE_MAX, SCORE_MAX);
                completed_depth_val = empties;
            }
            return true;
        }
        if (lo < hi) return false;
        if (is_main) {
            if (proven_move >= 0 && proven_move < 64 && ((root_moves >> proven_move) & 1ULL)) {
                best_move_val = proven_move;
            }
            completed_depth_val = empties;
        }
        score_val = std::clamp(lo * SCORE_UNIT, -SCORE_MAX, SCORE_MAX);
        return true;
    }

    bool probe_sel_eg_wld(uint64_t P, uint64_t O, int empties, int ply, uint8_t use_lvl,
                          int guess_disc, const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                          int& out_wld_class, int& out_best_move, int& out_score_u,
                          bool is_main) noexcept {
        const uint64_t root_moves = bb::get_moves(P, O);
        if (use_lvl == kLadderStageWld) {
            const uint8_t parity = compute_parity(P, O);
            const bool st_solve = is_main && (cfg.num_threads <= 1);
            auto run_wld_win = [&](int a_w, int b_w, int& out_mv) noexcept -> int {
                return st_solve
                    ? detail::solve_endgame_root_window_abort<true>(
                          P, O, a_w, b_w, parity, empties, tt_, gen_, out_mv,
                          ts.nodes, ts.abort, ts.tid, ts.local_tt, mo_eval_.get())
                    : detail::solve_endgame_root_window_abort<false>(
                          P, O, a_w, b_w, parity, empties, tt_, gen_, out_mv,
                          ts.nodes, ts.abort, ts.tid, ts.local_tt, mo_eval_.get());
            };
            if (guess_disc >= 0) {
                int mv1 = out_best_move;
                const int sc1 = run_wld_win(0, 1, mv1);
                if (std::abs(sc1) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                    if (is_main) stop_flag_.store(true, std::memory_order_relaxed);
                    return false;
                }
                if (sc1 >= 1) {
                    out_wld_class = +1;
                    if (mv1 >= 0 && mv1 < 64 && ((root_moves >> mv1) & 1ULL)) out_best_move = mv1;
                    out_score_u = std::clamp(std::max(2 * SCORE_UNIT, sc1 * SCORE_UNIT), 2 * SCORE_UNIT, SCORE_MAX);
                    return true;
                }
                int mv2 = out_best_move;
                const int sc2 = run_wld_win(-1, 0, mv2);
                if (std::abs(sc2) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                    if (is_main) stop_flag_.store(true, std::memory_order_relaxed);
                    return false;
                }
                if (sc2 >= 0) {
                    out_wld_class = 0;
                    if (mv2 >= 0 && mv2 < 64 && ((root_moves >> mv2) & 1ULL)) out_best_move = mv2;
                    out_score_u = 0;
                } else {
                    out_wld_class = -1;
                    out_score_u = std::clamp(std::min(-2 * SCORE_UNIT, sc2 * SCORE_UNIT), -SCORE_MAX, -2 * SCORE_UNIT);
                }
                return true;
            } else {
                int mv1 = out_best_move;
                const int sc1 = run_wld_win(-1, 0, mv1);
                if (std::abs(sc1) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                    if (is_main) stop_flag_.store(true, std::memory_order_relaxed);
                    return false;
                }
                if (sc1 <= -1) {
                    out_wld_class = -1;
                    out_score_u = std::clamp(std::min(-2 * SCORE_UNIT, sc1 * SCORE_UNIT), -SCORE_MAX, -2 * SCORE_UNIT);
                    return true;
                }
                if (mv1 >= 0 && mv1 < 64 && ((root_moves >> mv1) & 1ULL)) out_best_move = mv1;
                int mv2 = out_best_move;
                const int sc2 = run_wld_win(0, 1, mv2);
                if (std::abs(sc2) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                    out_wld_class = 0;
                    out_score_u = 0;
                    if (is_main) stop_flag_.store(true, std::memory_order_relaxed);
                    return false;
                }
                if (sc2 >= 1) {
                    out_wld_class = +1;
                    if (mv2 >= 0 && mv2 < 64 && ((root_moves >> mv2) & 1ULL)) out_best_move = mv2;
                    out_score_u = std::clamp(std::max(2 * SCORE_UNIT, sc2 * SCORE_UNIT), 2 * SCORE_UNIT, SCORE_MAX);
                } else {
                    out_wld_class = 0;
                    out_score_u = 0;
                }
                return true;
            }
        }

        // E37-A2: MPC level (5, 4, 3, 2, 1): continuous +/-1.0 disc zero-windows [127, 128] / [-128, -127]
        constexpr int kWinA  =  SCORE_UNIT - 1;  // +127 (+0.992 discs) -> exact [0, 1]
        constexpr int kWinB  =  SCORE_UNIT;      // +128 (+1.000 discs)
        constexpr int kDrawA = -SCORE_UNIT;      // -128 (-1.000 discs) -> exact [-1, 0]
        constexpr int kDrawB = -SCORE_UNIT + 1;  // -127 (-0.992 discs)
        if (guess_disc >= 0) {
            int mv1 = out_best_move;
            const int sc1 = search_root_window(P, O, empties, kWinA, kWinB, ply, use_lvl, cfg, eval, ts, mv1);
            if (std::abs(sc1) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                if (is_main) stop_flag_.store(true, std::memory_order_relaxed);
                return false;
            }
            if (sc1 >= kWinB) {
                out_wld_class = +1;
                if (mv1 >= 0 && mv1 < 64 && ((root_moves >> mv1) & 1ULL)) out_best_move = mv1;
                out_score_u = std::clamp(std::max(2 * SCORE_UNIT, sc1), 2 * SCORE_UNIT, SCORE_MAX);
                return true;
            }
            int mv2 = out_best_move;
            const int sc2 = search_root_window(P, O, empties, kDrawA, kDrawB, ply, use_lvl, cfg, eval, ts, mv2);
            if (std::abs(sc2) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                if (is_main) stop_flag_.store(true, std::memory_order_relaxed);
                return false;
            }
            if (sc2 >= kDrawB) {
                out_wld_class = 0;
                if (mv2 >= 0 && mv2 < 64 && ((root_moves >> mv2) & 1ULL)) out_best_move = mv2;
                out_score_u = 0;
            } else {
                out_wld_class = -1;
                out_score_u = std::clamp(std::min(-2 * SCORE_UNIT, sc2), -SCORE_MAX, -2 * SCORE_UNIT);
            }
            return true;
        } else {
            int mv1 = out_best_move;
            const int sc1 = search_root_window(P, O, empties, kDrawA, kDrawB, ply, use_lvl, cfg, eval, ts, mv1);
            if (std::abs(sc1) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                if (is_main) stop_flag_.store(true, std::memory_order_relaxed);
                return false;
            }
            if (sc1 <= kDrawA) {
                out_wld_class = -1;
                out_score_u = std::clamp(std::min(-2 * SCORE_UNIT, sc1), -SCORE_MAX, -2 * SCORE_UNIT);
                return true;
            }
            if (mv1 >= 0 && mv1 < 64 && ((root_moves >> mv1) & 1ULL)) out_best_move = mv1;
            int mv2 = out_best_move;
            const int sc2 = search_root_window(P, O, empties, kWinA, kWinB, ply, use_lvl, cfg, eval, ts, mv2);
            if (std::abs(sc2) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                out_wld_class = 0;
                out_score_u = 0;
                if (is_main) stop_flag_.store(true, std::memory_order_relaxed);
                return false;
            }
            if (sc2 >= kWinB) {
                out_wld_class = +1;
                if (mv2 >= 0 && mv2 < 64 && ((root_moves >> mv2) & 1ULL)) out_best_move = mv2;
                out_score_u = std::clamp(std::max(2 * SCORE_UNIT, sc2), 2 * SCORE_UNIT, SCORE_MAX);
            } else {
                out_wld_class = 0;
                out_score_u = 0;
            }
            return true;
        }
    }

    void worker_loop(int tid) {
        uint64_t seen_epoch = 0;
        uint64_t seen_eval_epoch = 0;
        uint64_t seen_aux_epoch = 0;
        detail::ThreadState ts{};
        ts.tid = tid;
        Eval local_eval = [&]() {
            std::lock_guard<std::mutex> lk(pool_mtx_);
            seen_eval_epoch = eval_epoch_;
            seen_aux_epoch = aux_epoch_;
            return base_eval_;
        }();
        std::unique_ptr<LocalEndgameTT> local_tt;
        std::unique_ptr<detail::CorrectionHistory> local_corr_hist;

        while (true) {
            uint64_t P = 0, O = 0;
            int ply = 0;
            int target_depth = 0;
            SearchConfig cfg{};
            std::chrono::steady_clock::time_point deadline{};
            bool has_deadline = false;

            {
                std::unique_lock<std::mutex> lk(pool_mtx_);
                pool_cv_.wait(lk, [&]() { return shutdown_ || (job_epoch_ != seen_epoch); });
                if (shutdown_) return;
                seen_epoch = job_epoch_;
                if (seen_eval_epoch != eval_epoch_) {
                    local_eval = base_eval_;
                    seen_eval_epoch = eval_epoch_;
                }
                if (seen_aux_epoch != aux_epoch_) {
                    if (local_corr_hist) local_corr_hist->clear();
                    if (local_tt) local_tt->clear();
                    seen_aux_epoch = aux_epoch_;
                }
                P = job_P_;
                O = job_O_;
                ply = job_ply_;
                target_depth = job_target_depth_;
                cfg = job_cfg_;
                deadline = job_deadline_;
                has_deadline = job_has_deadline_;
            }

            local_eval.reset(P, O);
            ts.nodes = 0;
            ts.abort = AbortGuard{&stop_flag_, has_deadline, deadline, false};
            ts.clear_heuristics();
            ts.cmh_scale_q4 = (cfg.cmh_scale > 0.0f)
                ? static_cast<int32_t>(std::lround(static_cast<double>(cfg.cmh_scale) * 16.0)) : 0;
            if (cfg.use_corr_hist) {
                if (!local_corr_hist) local_corr_hist = std::make_unique<detail::CorrectionHistory>();
                ts.corr_hist = local_corr_hist.get();
                ts.corr_scale_q8 = static_cast<int32_t>(std::lround(static_cast<double>(cfg.corr_hist_scale) * 256.0));
            } else {
                ts.corr_hist = nullptr;
            }

            const uint8_t mpc_lvl = resolve_midgame_mpc_level(cfg);
            const int empties = 64 - bb::popcount(P | O);
            const bool has_soft = (cfg.soft_time_limit_ms > 0);
            const bool ladder_timed = cfg.endgame_ladder && (has_soft || has_deadline);
            const int rem_for_sd = (cfg.remaining_game_ms > 0)
                ? cfg.remaining_game_ms
                : std::max(cfg.time_limit_ms, cfg.soft_time_limit_ms * 6);
            const int ladder_start_empties = std::max(25, std::min(cfg.endgame_mpc_empties, MpcTable::kEgMpcMaxEmpties));
            const bool use_eg_ladder = ladder_timed && (empties <= ladder_start_empties);

            const int eff_exact_eg = use_eg_ladder
                ? 16
                : ((has_deadline && cfg.time_limit_ms < 100)
                       ? std::min(cfg.endgame_exact_empties, 19)
                       : cfg.endgame_exact_empties);
            const int eff_wld_eg = use_eg_ladder
                ? 0
                : ((has_deadline && cfg.time_limit_ms < 100)
                       ? std::min(cfg.endgame_wld_empties, 21)
                       : cfg.endgame_wld_empties);
            const bool exact_eg = (empties <= eff_exact_eg);
            const bool wld_eg   = (!ladder_timed && !exact_eg && eff_wld_eg > eff_exact_eg &&
                                   empties <= eff_wld_eg);
            const bool sel_eg   = (!ladder_timed && !exact_eg && cfg.mpc_enabled && mpc_ != nullptr &&
                                   cfg.endgame_mpc_empties > eff_exact_eg &&
                                   empties <= cfg.endgame_mpc_empties &&
                                   mpc_->has_eg_entries());
            const bool ladder_stages = use_eg_ladder && !exact_eg;
            if (cfg.use_local_tt && (exact_eg || wld_eg || sel_eg || ladder_stages || empties <= MpcTable::kEgMpcMaxEmpties)) {
                if (!local_tt) local_tt = std::make_unique<LocalEndgameTT>();
                ts.local_tt = local_tt.get();
            } else {
                ts.local_tt = nullptr;
            }
            const int sel_warmup_cap = (empties >= 27) ? 10 : 8;
            int warmup_depth = exact_eg
                ? ((empties <= 12) ? 0 : std::min(6, empties - 2))
                : (ladder_stages
                       ? ((empties <= 20)
                              ? std::min({cfg.max_depth, 8, std::max(1, empties - 2)})
                              : (empties == 21
                                     ? std::min(cfg.max_depth, 10)
                                     : (empties == 22
                                            ? std::min(cfg.max_depth, 12)
                                            : std::min(cfg.max_depth, 16))))
                       : (wld_eg ? std::min({cfg.max_depth, 8, std::max(1, empties - 2)})
                                 : (sel_eg ? std::min({cfg.max_depth, sel_warmup_cap, std::max(1, empties - 2)})
                                           : target_depth)));

            const int start_d = (ladder_stages && warmup_depth > 0) ? ((warmup_depth & 1) ? 1 : 2) : (1 + (tid & 1));
            const int step_d  = ladder_stages ? 2 : 1;
            int warmup_score = std::clamp<int>(local_eval.evaluate(P, O, ply).score, -SCORE_MAX, SCORE_MAX);
            for (int d = start_d; d <= warmup_depth; d += step_d) {
                if (stop_flag_.load(std::memory_order_relaxed) ||
                    (ladder_stages && shared_in_ladder_.load(std::memory_order_relaxed))) {
                    break;
                }
                int dummy_move = MOVE_NONE;
                int sc = search_root(P, O, d, ply, mpc_lvl, cfg, local_eval, ts, dummy_move);
                if (std::abs(sc) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                    break;
                }
                warmup_score = std::clamp(sc, -SCORE_MAX, SCORE_MAX);
            }
            if (ladder_stages && !stop_flag_.load(std::memory_order_relaxed)) {
                const bool has_eg_mpc = (cfg.mpc_enabled && mpc_ != nullptr &&
                                         mpc_->has_eg_entries() && empties <= MpcTable::kEgMpcMaxEmpties);
                if (cfg.eg_wld_first && has_eg_mpc && empties >= 23 && empties <= 28) {
                    std::vector<uint8_t> wld_tiers;
                    if (empties >= 27) {
                        wld_tiers = {5, 4, 3};
                    } else if (empties >= 25) {
                        wld_tiers = {5, 4, 3, 2};
                    } else {
                        wld_tiers = {5, 3, 2, kLadderStageWld};
                    }
                    SearchConfig ladder_cfg = cfg;
                    ladder_cfg.endgame_mpc_empties    = std::max(cfg.endgame_mpc_empties, empties);
                    ladder_cfg.multi_stage_mpc        = true;
                    ladder_cfg.endgame_exact_empties  = std::min(cfg.endgame_exact_empties, cfg.endgame_mpc_leaf_exact);

                    bool have_wld = false;
                    int cur_wld = 0;
                    uint8_t best_proven_lvl = 5;
                    for (size_t si = 0; si < wld_tiers.size(); ++si) {
                        if (stop_flag_.load(std::memory_order_relaxed)) break;
                        const int sh_si = shared_ladder_stage_.load(std::memory_order_relaxed);
                        if (sh_si > static_cast<int>(si)) {
                            si = static_cast<size_t>(sh_si);
                            if (si >= wld_tiers.size()) break;
                        }
                        const uint8_t st_lvl = wld_tiers[si];
                        int wld_c = 0;
                        int dummy_move = MOVE_NONE;
                        int wld_sc = warmup_score;
                        const int guess_disc = (tid & 1) ? -2 : 0;
                        if (!probe_sel_eg_wld(P, O, empties, ply, st_lvl, guess_disc, ladder_cfg,
                                              local_eval, ts, wld_c, dummy_move, wld_sc, false)) {
                            break;
                        }
                        have_wld = true;
                        cur_wld = wld_c;
                        best_proven_lvl = st_lvl;
                        warmup_score = wld_sc;
                    }
                    if (have_wld && cur_wld != 0 && !stop_flag_.load(std::memory_order_relaxed)) {
                        const uint8_t ref_lvl = (best_proven_lvl == kLadderStageWld)
                            ? static_cast<uint8_t>(2) : best_proven_lvl;
                        int dummy_move = MOVE_NONE;
                        int dummy_cd = 0;
                        const auto dummy_tp = std::chrono::steady_clock::time_point{};
                        if (cur_wld == +1) {
                            (void)run_sel_eg_nws_bounded(
                                P, O, empties, ply, ref_lvl, ladder_cfg, local_eval, ts,
                                dummy_move, warmup_score, dummy_cd, false,
                                2, 64, true, false, 3, false, dummy_tp
                            );
                        } else {
                            (void)run_sel_eg_nws_bounded(
                                P, O, empties, ply, ref_lvl, ladder_cfg, local_eval, ts,
                                dummy_move, warmup_score, dummy_cd, false,
                                -64, -2, false, true, 3, false, dummy_tp
                            );
                        }
                    }
                } else {
                std::vector<uint8_t> stages = build_eg_ladder_stages(empties, has_eg_mpc, rem_for_sd);
                SearchConfig ladder_cfg = cfg;
                ladder_cfg.endgame_mpc_empties    = std::max(cfg.endgame_mpc_empties, empties);
                ladder_cfg.multi_stage_mpc        = true;
                ladder_cfg.endgame_exact_empties  = std::min(cfg.endgame_exact_empties, cfg.endgame_mpc_leaf_exact);

                SearchConfig exact_cfg = cfg;
                exact_cfg.endgame_exact_empties = std::max(cfg.endgame_exact_empties, empties);

                for (size_t si = 0; si < stages.size(); ++si) {
                    if (stop_flag_.load(std::memory_order_relaxed)) break;
                    const int sh_si = shared_ladder_stage_.load(std::memory_order_relaxed);
                    if (sh_si > static_cast<int>(si)) {
                        si = static_cast<size_t>(sh_si);
                        if (si >= stages.size()) break;
                    }
                    const uint8_t st_lvl = stages[si];
                    int dummy_move = MOVE_NONE;
                    int dummy_cd   = 0;
                    if (st_lvl == kLadderStageExact) {
                        (void)search_root(P, O, empties, ply, 0, exact_cfg, local_eval, ts,
                                          dummy_move, nullptr, warmup_score);
                    } else if (st_lvl == kLadderStageWld) {
                        const uint8_t parity = compute_parity(P, O);
                        const int p1_a = (tid & 1) ? -1 : 0;
                        const int p1_b = (tid & 1) ? 0  : 1;
                        int dummy = MOVE_NONE;
                        int sc1 = detail::solve_endgame_root_window_abort<false>(
                            P, O, p1_a, p1_b, parity, empties, tt_, gen_, dummy,
                            ts.nodes, ts.abort, tid, ts.local_tt, mo_eval_.get()
                        );
                        if (std::abs(sc1) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                            break;
                        }
                        if ((tid & 1) == 0 && sc1 <= 0) {
                            (void)detail::solve_endgame_root_window_abort<false>(
                                P, O, -1, 0, parity, empties, tt_, gen_, dummy,
                                ts.nodes, ts.abort, tid, ts.local_tt, mo_eval_.get()
                            );
                        } else if ((tid & 1) != 0 && sc1 >= 0) {
                            (void)detail::solve_endgame_root_window_abort<false>(
                                P, O, 0, 1, parity, empties, tt_, gen_, dummy,
                                ts.nodes, ts.abort, tid, ts.local_tt, mo_eval_.get()
                            );
                        }
                    } else {
                        if (!run_sel_eg_nws(P, O, empties, ply, st_lvl, ladder_cfg, local_eval, ts,
                                                   dummy_move, warmup_score, dummy_cd, false)) {
                            break;
                        }
                        if (si + 1 < stages.size() && stages[si + 1] != kLadderStageExact) {
                            if (std::abs(warmup_score) >= SCORE_MAX && stages.back() == kLadderStageExact) {
                                si = stages.size() - 2;
                            } else if (st_lvl > 3 && can_borrow_exact(empties, rem_for_sd, cfg.eg_borrow_scale)) {
                                for (size_t k = si + 1; k + 1 < stages.size(); ++k) {
                                    if (stages[k] == 3) {
                                        si = k - 1;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                }
            }
            const bool do_eg_safety = !ladder_stages && (has_deadline || has_soft) && (exact_eg || wld_eg) &&
                                      (empties >= 19) &&
                                      cfg.mpc_enabled && mpc_ != nullptr &&
                                      mpc_->has_eg_entries() &&
                                      empties <= MpcTable::kEgMpcMaxEmpties;
            if (do_eg_safety && !stop_flag_.load(std::memory_order_relaxed)) {
                SearchConfig safety_cfg = cfg;
                safety_cfg.endgame_mpc_empties = std::max(cfg.endgame_mpc_empties, empties);
                safety_cfg.endgame_exact_empties = std::min(cfg.endgame_exact_empties, cfg.endgame_mpc_leaf_exact);
                safety_cfg.multi_stage_mpc     = true;
                int dummy_move = MOVE_NONE;
                int dummy_cd   = 0;
                (void)run_sel_eg_nws(P, O, empties, ply, 4, safety_cfg, local_eval, ts,
                                            dummy_move, warmup_score, dummy_cd, false);
            }
            if (!ladder_stages && exact_eg && !stop_flag_.load(std::memory_order_relaxed)) {
                int dummy_move = MOVE_NONE;
                SearchConfig exact_cfg = cfg;
                exact_cfg.endgame_exact_empties = std::max(cfg.endgame_exact_empties, empties);
                (void)search_root(P, O, empties, ply, 0, exact_cfg, local_eval, ts,
                                  dummy_move, nullptr, warmup_score);
            } else if (!ladder_stages && !exact_eg && !stop_flag_.load(std::memory_order_relaxed)) {
                bool wld_done = false;
                if (wld_eg) {
                    const uint8_t parity = compute_parity(P, O);
                    const int p1_a = (tid & 1) ? -1 : 0;
                    const int p1_b = (tid & 1) ? 0  : 1;
                    int dummy = MOVE_NONE;
                    int sc1 = detail::solve_endgame_root_window_abort(
                        P, O, p1_a, p1_b, parity, empties, tt_, gen_, dummy,
                        ts.nodes, ts.abort, tid, ts.local_tt, mo_eval_.get()
                    );
                    if (std::abs(sc1) < SCORE_ABORT && !stop_flag_.load(std::memory_order_relaxed)) {
                        if ((tid & 1) == 0 && sc1 <= 0) {
                            int sc2 = detail::solve_endgame_root_window_abort(
                                P, O, -1, 0, parity, empties, tt_, gen_, dummy,
                                ts.nodes, ts.abort, tid, ts.local_tt, mo_eval_.get()
                            );
                            if (std::abs(sc2) < SCORE_ABORT && sc2 >= 0) wld_done = true;
                        } else if ((tid & 1) != 0 && sc1 >= 0) {
                            int sc2 = detail::solve_endgame_root_window_abort(
                                P, O, 0, 1, parity, empties, tt_, gen_, dummy,
                                ts.nodes, ts.abort, tid, ts.local_tt, mo_eval_.get()
                            );
                            if (std::abs(sc2) < SCORE_ABORT) wld_done = true;
                        } else if (((tid & 1) == 0 && sc1 >= 1) || ((tid & 1) != 0 && sc1 <= -1)) {
                            wld_done = ((tid & 1) == 0 && sc1 >= 1);
                        }
                    }
                }
                if (!wld_done && sel_eg && !stop_flag_.load(std::memory_order_relaxed)) {
                    int dummy_move = MOVE_NONE;
                    int dummy_cd   = 0;
                    if (cfg.multi_stage_mpc) {
                        const uint8_t target_lvl = (empties >= 28) ? 4 : ((empties >= 26) ? 3 : 2);
                        if (target_lvl < 4) {
                            if (run_sel_eg_nws(P, O, empties, ply, 4, cfg, local_eval, ts,
                                                      dummy_move, warmup_score, dummy_cd, false) &&
                                !stop_flag_.load(std::memory_order_relaxed)) {
                                (void)run_sel_eg_nws(P, O, empties, ply, target_lvl, cfg, local_eval, ts,
                                                            dummy_move, warmup_score, dummy_cd, false);
                            }
                        } else {
                            (void)run_sel_eg_nws(P, O, empties, ply, target_lvl, cfg, local_eval, ts,
                                                        dummy_move, warmup_score, dummy_cd, false);
                        }
                    } else {
                        const uint8_t eg_mpc_lvl = (cfg.mpc_enabled && mpc_ != nullptr && cfg.mpc_level > 0u)
                            ? MpcTable::midgame_mpc_level_for_t(cfg.endgame_mpc_t) : 0u;
                        (void)run_sel_eg_nws(P, O, empties, ply, eg_mpc_lvl, cfg, local_eval, ts,
                                                    dummy_move, warmup_score, dummy_cd, false);
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lk(pool_mtx_);
                worker_nodes_[static_cast<size_t>(tid - 1)] = ts.nodes;
                if (--active_workers_ == 0) {
                    done_cv_.notify_one();
                }
            }
        }
    }

    // E13-C: MPC fail-hard-proof clear-gap verification at depth max(6, d - 4).
    // Returns true iff every legal root move other than best_sq fails low below (best_score - gap_units).
    bool is_root_move_clear_gap(uint64_t P, uint64_t O, int ply, int best_sq, int best_score,
                                int d, int gap_units, uint8_t mpc_lvl,
                                const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts) noexcept {
        uint64_t moves = bb::get_moves(P, O);
        if (best_sq < 0 || best_sq >= 64 || ((moves >> best_sq) & 1ULL) == 0ULL) return false;
        moves &= ~(1ULL << best_sq);
        if (moves == 0ULL) return true;
        const int ver_d = std::max(6, d - 4);
        const int thr = std::clamp(best_score - gap_units, -SCORE_MAX + 1, SCORE_MAX);
        const bb::FlipContextHybrid fctx(P, O);
        uint64_t m = moves;
        while (m) {
            const int sq = bb::ctz(m);
            m &= (m - 1);
            const uint64_t fl = fctx.calc_flip_unchecked(sq);
            const uint64_t cP = O ^ fl;
            if (cP == 0ULL) return false;
            const uint64_t cO = P ^ fl ^ (1ULL << sq);
            if constexpr (Eval::kIncremental) {
                eval.make_move(P, O, sq, fl);
            }
            const int sc = pvs(cP, cO, ver_d - 1, -thr, -thr + 1, ply + 1, false,
                               mpc_lvl, cfg, eval, ts, static_cast<uint8_t>(sq));
            if constexpr (Eval::kIncremental) {
                eval.unmake_move(P, O, sq, fl);
            }
            if (std::abs(sc) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                return false;
            }
            if (-sc >= thr) {
                return false;
            }
        }
        return true;
    }

    int search_root(uint64_t P, uint64_t O, int depth, int ply, uint8_t mpc_lvl,
                    const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                    int& out_best_move, bool* out_easy_move = nullptr,
                    int guess_score_hint = SCORE_INF,
                    double* out_pv_node_share = nullptr) noexcept {
        return search_root_window(P, O, depth, -SCORE_INF, SCORE_INF, ply, mpc_lvl, cfg,
                                  eval, ts, out_best_move, out_easy_move, guess_score_hint,
                                  out_pv_node_share);
    }

    int search_root_window(uint64_t P, uint64_t O, int depth, int alpha_in, int beta_in,
                           int ply, uint8_t mpc_lvl,
                           const SearchConfig& cfg, Eval& eval, detail::ThreadState& ts,
                           int& out_best_move, bool* out_easy_move = nullptr,
                           int guess_score_hint = SCORE_INF,
                           double* out_pv_node_share = nullptr) noexcept {
        const int empties = 64 - bb::popcount(P | O);
        const bool st = (cfg.num_threads <= 1);
        if (mpc_lvl == 0 && empties <= cfg.endgame_exact_empties && depth >= empties) {
            const uint8_t parity = compute_parity(P, O);
            const uint64_t root_moves = bb::get_moves(P, O);
            if (alpha_in > -SCORE_MAX || beta_in < SCORE_MAX) {
                int a_eg = std::clamp(floor_div128(alpha_in), -64, 64);
                int b_eg = std::clamp(ceil_div128(beta_in), -64, 64);
                if (a_eg >= b_eg) b_eg = a_eg + 1;
                int win_move = out_best_move;
                const int sc = (cfg.num_threads <= 1)
                    ? detail::solve_endgame_root_window_abort<true>(
                          P, O, a_eg, b_eg, parity, empties, tt_, gen_, win_move,
                          ts.nodes, ts.abort, ts.tid, ts.local_tt, mo_eval_.get())
                    : detail::solve_endgame_root_window_abort<false>(
                          P, O, a_eg, b_eg, parity, empties, tt_, gen_, win_move,
                          ts.nodes, ts.abort, ts.tid, ts.local_tt, mo_eval_.get());
                if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;
                if ((sc > a_eg || out_best_move == MOVE_NONE) &&
                    win_move >= 0 && win_move < 64 && ((root_moves >> win_move) & 1ULL)) {
                    out_best_move = win_move;
                }
                return std::clamp(sc * SCORE_UNIT, -SCORE_MAX, SCORE_MAX);
            }
            int lo = -64;
            int hi = 64;
            int best_m = out_best_move;
            bool have_lo = false;
            bool have_hi = false;

            TTData td{};
            const bool has_td = tt_probe_fast(hash_board(P, O), td, st);
            if (has_td && td.is_exact && td.mpc_level == 0 && td.depth >= empties) {
                if (td.score_lo >= -64 && td.score_lo <= 64) {
                    lo = std::max(lo, (static_cast<int>(td.score_lo) + 1) & ~1);
                    have_lo = true;
                    if (td.best_move < 64 && ((root_moves >> td.best_move) & 1ULL)) {
                        best_m = static_cast<int>(td.best_move);
                    }
                }
                if (td.score_hi >= -64 && td.score_hi <= 64) {
                    hi = std::min(hi, static_cast<int>(td.score_hi) & ~1);
                    have_hi = true;
                }
                if (lo >= hi) {
                    if (lo == hi && best_m >= 0 && best_m < 64 && ((root_moves >> best_m) & 1ULL)) {
                        out_best_move = best_m;
                        return lo * SCORE_UNIT;
                    }
                    lo = -64;
                    hi = 64;
                    have_lo = false;
                    have_hi = false;
                }
            }

            int guess_disc = 0;
            if (std::abs(guess_score_hint) <= SCORE_MAX) {
                guess_disc = floor_div128(guess_score_hint);
            } else if (has_td) {
                if (td.is_exact && td.score_lo >= -64 && td.score_lo <= 64) {
                    guess_disc = td.score_lo;
                } else if (!td.is_exact && td.score_lo >= -SCORE_MAX && td.score_lo <= SCORE_MAX) {
                    guess_disc = floor_div128(td.score_lo);
                }
            }
            guess_disc = std::clamp(guess_disc, lo, hi);

            int step = 2;
            const int tid_off = (ts.tid == 0) ? 0 : ((ts.tid == 1) ? 2 : ((ts.tid == 2) ? -2 : 4));
            int test = (empties >= 20 && ts.abort.has_deadline && std::abs(guess_disc) <= 4)
                ? (((guess_disc >= 0) ? 2 : 0) + tid_off)
                : std::clamp(((guess_disc + tid_off) + 1) & ~1, -62, 64);
            if (lo < hi) {
                if ((test & 1) != 0) ++test;
                test = std::clamp(test, lo + 2, hi);
            }
            while (lo < hi) {
                int step_move = MOVE_NONE;
                int sc = (cfg.num_threads <= 1)
                    ? detail::solve_endgame_root_window_abort<true>(
                          P, O, test - 1, test, parity, empties, tt_, gen_, step_move,
                          ts.nodes, ts.abort, ts.tid, ts.local_tt, mo_eval_.get())
                    : detail::solve_endgame_root_window_abort<false>(
                          P, O, test - 1, test, parity, empties, tt_, gen_, step_move,
                          ts.nodes, ts.abort, ts.tid, ts.local_tt, mo_eval_.get());
                if (std::abs(sc) >= SCORE_ABORT) {
                    if (best_m >= 0 && best_m < 64 && ((root_moves >> best_m) & 1ULL) &&
                        ((have_lo && (lo >= 2 || (lo >= 0 && guess_disc <= 2))) || out_best_move == MOVE_NONE)) {
                        out_best_move = best_m;
                    }
                    return SCORE_ABORT;
                }
                if (sc >= test) {
                    best_m = step_move;
                    int even_sc = (sc & 1) ? (sc + 1) : sc;
                    lo = std::min(hi, std::max(lo, std::max(test, even_sc)));
                    have_lo = true;
                } else {
                    int even_sc = (sc & 1) ? (sc - 1) : sc;
                    hi = std::max(lo, std::min(hi, std::min(test - 2, even_sc)));
                    have_hi = true;
                }
                if (lo < hi) {
                    if (!have_hi) {
                        test = std::min(hi, lo + step);
                        step = std::min(step * 2, 32);
                    } else if (!have_lo) {
                        test = std::max(lo + 2, hi - step + 2);
                        step = std::min(step * 2, 32);
                    } else {
                        int half = (hi - lo) / 2;
                        test = lo + ((half + 1) & ~1);
                        if (test <= lo) test = lo + 2;
                    }
                    if ((test & 1) != 0) ++test;
                    test = std::clamp(test, lo + 2, hi);
                }
            }
            if (best_m < 0 || best_m >= 64) {
                const uint64_t rm = bb::get_moves(P, O);
                if (rm != 0ULL) best_m = bb::ctz(rm);
            }
            if (best_m >= 0 && best_m < 64) out_best_move = best_m;
            return lo * SCORE_UNIT;
        }

        const uint64_t nodes_before = ts.nodes;
        uint64_t moves = bb::get_moves(P, O);
        const uint64_t key = hash_board(P, O);
        TTData td{};
        uint8_t tt_m1 = MOVE_NONE;
        uint8_t tt_m2 = MOVE_NONE;
        if (depth >= 2 && pv_tt_probe_fast(key, td, st)) {
            tt_m1 = td.best_move;
            tt_m2 = td.second_move;
        }
        if (tt_probe_fast(key, td, st)) {
            if (tt_m1 == MOVE_NONE) {
                tt_m1 = td.best_move;
                tt_m2 = td.second_move;
            } else if (tt_m2 == MOVE_NONE) {
                if (td.best_move < 64 && td.best_move != tt_m1) {
                    tt_m2 = td.best_move;
                } else if (td.second_move < 64 && td.second_move != tt_m1) {
                    tt_m2 = td.second_move;
                }
            }
        }

        [[maybe_unused]] detail::pre_inv_state_t<Eval> root_mo_st{};
        if constexpr (detail::has_reg_diff_v<Eval>) {
            if (depth >= 4) {
                eval.prepare_d1_state(root_mo_st);
            }
        }

        struct OrderedMove {
            uint64_t cP;
            uint64_t cO;
            uint64_t fl;
            int order_score;
            uint8_t sq;
        };
        OrderedMove list[MAX_MOVES];
        int n = 0;
        uint64_t m = moves;
        while (m) {
            int sq = bb::ctz(m);
            m &= (m - 1);
            uint64_t fl = bb::calc_flip_unchecked(P, O, sq);
            uint64_t cP = O ^ fl;
            uint64_t cO = P ^ fl ^ (1ULL << sq);
            int ord;
            if (sq == tt_m1) {
                ord = 1 << 30;
            } else if (sq == tt_m2) {
                ord = 1 << 29;
            } else {
                const uint64_t c_moves = bb::get_moves(cP, cO);
                const int opp_wmob = bb::popcount(c_moves) + bb::popcount_corners(c_moves);
                const int opp_wpot = bb::get_weighted_potential_mobility(cP, cO);
                const int kc_bonus = (sq == ts.killers[ply & 63][0]) ? 48
                                   : ((sq == ts.killers[ply & 63][1]) ? 32 : 0);
                const int base = ts.history[ply & 1][sq] + detail::STATIC_SQ_BONUS[sq]
                               - opp_wmob * 24 - opp_wpot * 12 + kc_bonus;
                if (depth >= 4) {
                    int child_eval;
                    if constexpr (detail::has_mo_delta_v<Eval>) {
                        child_eval = eval.eval_mo_delta_neon(root_mo_st, sq, fl, ply + 1);
                    } else if constexpr (detail::has_reg_diff_v<Eval>) {
                        child_eval = eval.eval_linear64_delta_neon(root_mo_st, sq, fl, ply + 1);
                    } else {
                        child_eval = eval.evaluate_stateless_fast(cP, cO, ply + 1).score;
                    }
                    ord = -child_eval + (base >> 2);
                } else {
                    ord = base;
                }
                if (ts.tid > 0) {
                    ord += ((sq * 5 + ts.tid * 11) & 15);
                }
            }
            list[n++] = OrderedMove{cP, cO, fl, ord, static_cast<uint8_t>(sq)};
        }

        if (n == 0) return eval.evaluate(P, O, ply).score;

        const int a0 = alpha_in;
        const int b0 = beta_in;
        int alpha = alpha_in;
        const int beta = beta_in;
        int best = -SCORE_INF;
        int second_best = -SCORE_INF;
        uint8_t best_sq = MOVE_NONE;
        bool beta_cut = false;
        uint64_t move0_nodes = 0ULL;

        const bool root_eg_mo3_avail  = (mo_eval_ != nullptr && mo_eval_->loaded && mo_eval_->is_v3());
        const bool root_mid_mo3_avail = (mid_mo_eval_ != nullptr && mid_mo_eval_->is_valid());
        const bool root_has_mo3 = (depth >= 5) && ((depth >= empties) ? root_eg_mo3_avail : root_mid_mo3_avail);
        eval::EndgameMoEval::MoState3 root_inv_mo3{};
        if (root_has_mo3) {
            root_inv_mo3 = eval::EndgameMoEval::invert_v3(eval::EndgameMoEval::init_state_v3(P, O));
        }

        for (int i = 0; i < n; ++i) {
            int best_idx = i;
            for (int j = i + 1; j < n; ++j) {
                if (list[j].order_score > list[best_idx].order_score) {
                    best_idx = j;
                }
            }
            if (best_idx != i) std::swap(list[i], list[best_idx]);

            const auto& mv = list[i];
            eval::EndgameMoEval::MoState3 root_child_mo3{};
            const eval::EndgameMoEval::MoState3* root_child_mo3_ptr = nullptr;
            if (root_has_mo3) {
                root_child_mo3 = eval::EndgameMoEval::step_from_inv_v3(root_inv_mo3, mv.sq, mv.fl);
                root_child_mo3_ptr = &root_child_mo3;
            }
            if constexpr (Eval::kIncremental) {
                eval.make_move(P, O, mv.sq, mv.fl);
            }
            int sc;
            if (i == 0) {
                const bool root_is_pv = (beta > alpha + 1);
                const uint64_t n0_before = ts.nodes;
                sc = pvs(mv.cP, mv.cO, depth - 1, -beta, -alpha, ply + 1, root_is_pv, mpc_lvl, cfg, eval, ts,
                         mv.sq, ~0ULL, 0, 0.0f, 0ULL, root_child_mo3_ptr, !root_is_pv);
                move0_nodes = ts.nodes - n0_before;
                if (std::abs(sc) < SCORE_ABORT) sc = -sc;
            } else {
                sc = pvs(mv.cP, mv.cO, depth - 1, -alpha - 1, -alpha, ply + 1, false, mpc_lvl, cfg, eval, ts,
                         mv.sq, ~0ULL, 0, 0.0f, 0ULL, root_child_mo3_ptr, true);
                if (std::abs(sc) < SCORE_ABORT) {
                    sc = -sc;
                    if (sc > alpha && sc < beta) {
                        sc = pvs(mv.cP, mv.cO, depth - 1, -beta, -alpha, ply + 1, true, mpc_lvl, cfg, eval, ts,
                                 mv.sq, ~0ULL, 0, 0.0f, 0ULL, root_child_mo3_ptr, false);
                        if (std::abs(sc) < SCORE_ABORT) sc = -sc;
                    }
                }
            }
            if constexpr (Eval::kIncremental) {
                eval.unmake_move(P, O, mv.sq, mv.fl);
            }
            if (std::abs(sc) >= SCORE_ABORT) return SCORE_ABORT;

            if (sc > best) {
                if (best > second_best) second_best = best;
                best = sc;
                best_sq = mv.sq;
                if (best > alpha) {
                    alpha = best;
                    if (alpha >= beta || best >= SCORE_MAX) {
                        beta_cut = true;
                        break;
                    }
                }
            } else if (sc > second_best) {
                second_best = sc;
            }
        }

        if (out_pv_node_share != nullptr) {
            const uint64_t total_iter_nodes = ts.nodes - nodes_before;
            *out_pv_node_share = (total_iter_nodes > 0ULL)
                ? (static_cast<double>(move0_nodes) / static_cast<double>(total_iter_nodes))
                : 1.0;
        }
        if (out_easy_move != nullptr) {
            *out_easy_move = (!beta_cut && best > a0 && best < b0 &&
                              (n == 1 || (second_best <= best - 384)));
        }

        if (best_sq != MOVE_NONE && (best > a0 || out_best_move == MOVE_NONE)) {
            out_best_move = static_cast<int>(best_sq);
        }
        if (ts.corr_hist != nullptr && depth >= 4 && std::abs(best) < SCORE_MAX - 128) {
            const int corr_static = apply_corr(
                eval_static_score_only(eval, P, O, ply, moves),
                P, O, ply, empties, MOVE_NONE, cfg, ts
            );
            const bool bound_ok = (best > a0 && best < b0) ||
                                  (best >= b0 && best > corr_static) ||
                                  (best <= a0 && best < corr_static);
            if (bound_ok) {
                ts.corr_hist->update(P, O, ply, empties, MOVE_NONE, depth, best - corr_static);
            }
        }
        const int16_t clamped  = static_cast<int16_t>(std::clamp(best, -SCORE_MAX, SCORE_MAX));
        const int16_t store_lo = (best > a0) ? clamped : static_cast<int16_t>(-SCORE_INF);
        const int16_t store_hi = (best < b0) ? clamped : static_cast<int16_t>( SCORE_INF);
        const uint8_t root_cost = encode_tt_cost(ts.nodes - nodes_before);
        tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                      store_lo, store_hi, best_sq, gen_, st, root_cost);
        if (depth >= 2) {
            pv_tt_store_fast(key, static_cast<uint8_t>(std::min(depth, 63)), false, mpc_lvl,
                             store_lo, store_hi, best_sq, gen_, st, root_cost);
        }
        return best;
    }

