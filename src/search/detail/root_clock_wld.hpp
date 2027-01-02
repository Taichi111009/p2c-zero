// Responsibility: SearchEngine public API, TT/MPC setup, search() iterative deepening, clock & WLD-first ladder.
// Included inside class SearchEngine<Eval>; complete member functions only.

public:
    SearchEngine(TranspositionTable& tt, const MpcTable* mpc = nullptr, Eval eval = Eval{})
        : tt_(tt), mpc_(mpc), base_eval_(eval) {
        detail::apply_mpc_fg_overrides(base_eval_, mpc_);
    }

    ~SearchEngine() {
        shutdown_pool();
    }

    SearchEngine(const SearchEngine&) = delete;
    SearchEngine& operator=(const SearchEngine&) = delete;

    void set_mpc(const MpcTable* mpc) noexcept {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        mpc_ = mpc;
        detail::apply_mpc_fg_overrides(base_eval_, mpc_);
        ++eval_epoch_;
    }
    void set_endgame_mo(std::shared_ptr<const eval::EndgameMoEval> mo) noexcept { mo_eval_ = std::move(mo); }
    const eval::EndgameMoEval* endgame_mo() const noexcept { return mo_eval_.get(); }
    void set_midgame_mo(std::shared_ptr<const eval::MidMoEval> mo) noexcept { mid_mo_eval_ = std::move(mo); }
    const eval::MidMoEval* midgame_mo() const noexcept { return mid_mo_eval_.get(); }
    const LocalEndgameTT* main_local_tt() const noexcept { return main_local_tt_.get(); }
    const detail::CorrectionHistory* main_corr_hist() const noexcept { return main_corr_hist_.get(); }
    void clear_aux_tt() noexcept {
        pv_tt_.clear();
        if (main_local_tt_) main_local_tt_->clear();
        if (main_corr_hist_) main_corr_hist_->clear();
        {
            std::lock_guard<std::mutex> lk(pool_mtx_);
            ++aux_epoch_;
        }
        last_real_mid_d_   = 0;
        last_real_mid_ms_  = 0.0;
        last_real_mid_ply_ = -1;
    }

    void bump_generation() noexcept { gen_ = static_cast<uint8_t>((gen_ + 1) & 0x0F); }
    uint8_t generation() const noexcept { return gen_; }

    uint8_t resolve_midgame_mpc_level(const SearchConfig& cfg) const noexcept {
        if (!cfg.mpc_enabled || mpc_ == nullptr || cfg.mpc_level == 0u) return 0u;
        return MpcTable::midgame_mpc_level_for_t(cfg.mpc_t_base);
    }

    // Prove via TT bounds or a narrow NWS on (cP, cO) that playing `sq` from (P, O)
    // yields score >= threshold (i.e. child value <= -threshold).
    bool prove_move_ge(uint64_t P, uint64_t O, int sq, int depth, int ply,
                       int threshold, const SearchConfig& cfg, uint64_t& out_nodes) noexcept {
        if (sq < 0 || sq >= 64) return false;
        const uint64_t fl = bb::calc_flip(P, O, sq);
        if (fl == 0ULL) return false;
        const uint64_t cP = O ^ fl;
        const uint64_t cO = P ^ fl ^ (1ULL << sq);
        const int c_empties = 64 - bb::popcount(cP | cO);
        const int c_depth = std::max(0, depth - 1);
        const uint8_t mpc_lvl = resolve_midgame_mpc_level(cfg);

        TTData ctd{};
        if (tt_.probe(hash_board(cP, cO), ctd)) {
            if (ctd.is_exact && ctd.mpc_level == 0 && ctd.depth >= c_empties) {
                if (ctd.score_lo > -SCORE_INF && -static_cast<int>(ctd.score_lo) * SCORE_UNIT < threshold) {
                    return false;
                }
                if (ctd.score_hi < SCORE_INF && -static_cast<int>(ctd.score_hi) * SCORE_UNIT >= threshold) {
                    return true;
                }
            } else if (!ctd.is_exact && ctd.depth >= c_depth && ctd.mpc_level <= mpc_lvl) {
                if (ctd.score_lo > -SCORE_INF && -static_cast<int>(ctd.score_lo) < threshold) {
                    return false;
                }
                if (ctd.score_hi < SCORE_INF && -static_cast<int>(ctd.score_hi) >= threshold) {
                    return true;
                }
            }
        }

        const int t = std::clamp(-threshold, -SCORE_INF + 2, SCORE_INF - 2);
        Eval ev = base_eval_;
        ev.reset(cP, cO);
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

        const int sc = pvs(cP, cO, c_depth, t, t + 1, ply + 1, false, mpc_lvl, cfg, ev, ts);
        out_nodes += ts.nodes;
        if (std::abs(sc) >= SCORE_ABORT) return false;
        return sc <= t;
    }

    // Phase E14-B: Lightweight 2nd-best move probe immediately after search()
    // on the same (P, O, ply) with TT already populated.
    // Searches all legal moves except best_sq at `probe_depth` with MPC `mpc_t`
    // via PVS/NWS, without any leaf re-search.
    bool find_second_best_move(uint64_t P, uint64_t O, int ply, int best_sq, int best_score,
                               int probe_depth, float mpc_t, const SearchConfig& base_cfg,
                               int& out_sq2, int& out_sc2, uint64_t& out_nodes,
                               int alpha_floor = -SCORE_INF) noexcept {
        (void)best_score;
        out_sq2 = MOVE_NONE;
        out_sc2 = -SCORE_INF;

        uint64_t moves = bb::get_moves(P, O);
        if (best_sq >= 0 && best_sq < 64) {
            moves &= ~(1ULL << best_sq);
        }
        if (moves == 0ULL) return false;

        const int empties = 64 - bb::popcount(P | O);
        const int eff_depth = std::clamp(probe_depth, 1, std::max(1, empties));

        SearchConfig cfg = base_cfg;
        cfg.max_depth     = eff_depth;
        cfg.time_limit_ms = 0;
        cfg.num_threads   = 1;
        cfg.mpc_enabled   = (mpc_ != nullptr && mpc_t > 0.0f);
        cfg.mpc_t_base    = mpc_t;
        cfg.mpc_level     = cfg.mpc_enabled ? MpcTable::midgame_mpc_level_for_t(mpc_t) : 0u;
        const uint8_t mpc_lvl = cfg.mpc_level;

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

        // Order alternative moves using TT hints (tt_m2 / tt_m1) + fast 1-ply eval
        const uint64_t key = hash_board(P, O);
        TTData td{};
        uint8_t tt_hint = MOVE_NONE;
        if (pv_tt_probe_fast(key, td, true)) {
            if (td.second_move < 64 && td.second_move != best_sq) tt_hint = td.second_move;
            else if (td.best_move < 64 && td.best_move != best_sq) tt_hint = td.best_move;
        }
        if (tt_hint == MOVE_NONE && tt_probe_fast(key, td, true)) {
            if (td.second_move < 64 && td.second_move != best_sq) tt_hint = td.second_move;
            else if (td.best_move < 64 && td.best_move != best_sq) tt_hint = td.best_move;
        }

        [[maybe_unused]] detail::pre_inv_state_t<Eval> root_mo_st{};
        if constexpr (detail::has_reg_diff_v<Eval>) {
            ev.prepare_d1_state(root_mo_st);
        }

        struct AltMove {
            uint64_t cP;
            uint64_t cO;
            uint64_t fl;
            int ord;
            uint8_t sq;
        };
        AltMove list[MAX_MOVES];
        int n = 0;
        const bb::FlipContextHybrid fctx(P, O);
        uint64_t m = moves;
        while (m) {
            const int sq = bb::ctz(m);
            m &= (m - 1);
            const uint64_t fl = fctx.calc_flip_unchecked(sq);
            const uint64_t cP = O ^ fl;
            const uint64_t cO = P ^ fl ^ (1ULL << sq);
            int ord;
            if (sq == tt_hint) {
                ord = 1 << 30;
            } else if (cP == 0ULL) {
                ord = 1 << 29;
            } else {
                int child_eval;
                if constexpr (detail::has_mo_delta_v<Eval>) {
                    child_eval = ev.eval_mo_delta_neon(root_mo_st, sq, fl, ply + 1);
                } else if constexpr (detail::has_reg_diff_v<Eval>) {
                    child_eval = ev.eval_linear64_delta_neon(root_mo_st, sq, fl, ply + 1);
                } else {
                    child_eval = ev.evaluate_stateless_fast(cP, cO, ply + 1).score;
                }
                ord = -child_eval;
            }
            list[n++] = AltMove{cP, cO, fl, ord, static_cast<uint8_t>(sq)};
        }

        int alpha = std::max(-SCORE_INF, alpha_floor);
        const int beta = SCORE_INF;
        int best_val = -SCORE_INF;
        int best_alt = MOVE_NONE;

        for (int i = 0; i < n; ++i) {
            int best_idx = i;
            for (int j = i + 1; j < n; ++j) {
                if (list[j].ord > list[best_idx].ord) best_idx = j;
            }
            if (best_idx != i) std::swap(list[i], list[best_idx]);
            const AltMove& am = list[i];

            int sc;
            if (am.cP == 0ULL) {
                sc = 64 * SCORE_UNIT;
            } else {
                if constexpr (Eval::kIncremental) {
                    ev.make_move(P, O, am.sq, am.fl);
                }
                if (i == 0) {
                    sc = -pvs(am.cP, am.cO, eff_depth - 1, -beta, -alpha, ply + 1, true,
                              mpc_lvl, cfg, ev, ts, am.sq);
                } else {
                    sc = -pvs(am.cP, am.cO, eff_depth - 1, -alpha - 1, -alpha, ply + 1, false,
                              mpc_lvl, cfg, ev, ts, am.sq);
                    if (sc > alpha && sc < beta && std::abs(sc) < SCORE_ABORT) {
                        sc = -pvs(am.cP, am.cO, eff_depth - 1, -beta, -alpha, ply + 1, true,
                                  mpc_lvl, cfg, ev, ts, am.sq);
                    }
                }
                if constexpr (Eval::kIncremental) {
                    ev.unmake_move(P, O, am.sq, am.fl);
                }
            }

            if (std::abs(sc) >= SCORE_ABORT) break;
            if (sc > best_val) {
                best_val = sc;
                best_alt = static_cast<int>(am.sq);
                if (sc > alpha) alpha = sc;
            }
        }

        out_nodes += ts.nodes;
        if (best_alt < 0 || best_alt >= 64) return false;
        if (alpha_floor > -SCORE_INF && best_val <= alpha_floor) return false;
        out_sq2 = best_alt;
        out_sc2 = std::clamp(best_val, -SCORE_MAX, SCORE_MAX);
        return true;
    }

    // Fast non-MPC full-width iterative deepening 1..max_depth for MPC calibration.
    void search_depths_for_mpc(uint64_t P, uint64_t O, int ply, int max_depth,
                               std::array<int, MpcTable::kMaxDepth + 1>& out_scores,
                               std::array<bool, MpcTable::kMaxDepth + 1>& out_valid,
                               uint64_t& out_nodes) noexcept {
        out_scores.fill(0);
        out_valid.fill(false);
        const int empties = 64 - bb::popcount(P | O);
        const int limit = std::min({max_depth, empties - 1, MpcTable::kMaxDepth});
        if (limit < 1 || bb::get_moves(P, O) == 0ULL) return;

        bump_generation();
        SearchConfig cfg{};
        cfg.max_depth = limit;
        cfg.endgame_exact_empties = 0;
        cfg.endgame_mpc_empties = 0;
        cfg.num_threads = 1;
        cfg.mpc_enabled = false;
        cfg.disable_lmr = true;

        Eval ev = base_eval_;
        ev.reset(P, O);
        out_scores[0] = std::clamp<int>(ev.evaluate(P, O, ply).score, -SCORE_MAX, SCORE_MAX);
        out_valid[0] = true;

        detail::ThreadState ts{};
        ts.tid = 0;
        ts.nodes = 0;
        std::atomic<bool> never_stop{false};
        ts.abort = AbortGuard{&never_stop, false, {}, false};
        ts.clear_heuristics();

        int best_m = bb::ctz(bb::get_moves(P, O));
        for (int d = 1; d <= limit; ++d) {
            int sc = search_root(P, O, d, ply, 0, cfg, ev, ts, best_m);
            if (std::abs(sc) >= SCORE_ABORT) break;
            out_scores[d] = std::clamp(sc, -SCORE_MAX, SCORE_MAX);
            out_valid[d] = true;
        }
        out_nodes += ts.nodes;
    }

    // E10-B: Clean single-depth non-MPC, non-LMR search with fresh TT per depth for non-circular MPC calibration.
    bool search_single_depth_clean(uint64_t P, uint64_t O, int ply, int depth,
                                   int& out_score, uint64_t& out_nodes) noexcept {
        out_score = 0;
        if (depth <= 0) {
            Eval ev = base_eval_;
            ev.reset(P, O);
            out_score = std::clamp<int>(ev.evaluate(P, O, ply).score, -SCORE_MAX, SCORE_MAX);
            return true;
        }
        if (bb::get_moves(P, O) == 0ULL) return false;
        tt_.clear();
        pv_tt_.clear();
        last_real_mid_d_   = 0;
        last_real_mid_ms_  = 0.0;
        last_real_mid_ply_ = -1;
        bump_generation();
        SearchConfig cfg{};
        cfg.max_depth = depth;
        cfg.endgame_exact_empties = 0;
        cfg.endgame_mpc_empties = 0;
        cfg.num_threads = 1;
        cfg.mpc_enabled = false;
        cfg.disable_lmr = true;

        Eval ev = base_eval_;
        ev.reset(P, O);
        detail::ThreadState ts{};
        ts.tid = 0;
        ts.nodes = 0;
        std::atomic<bool> never_stop{false};
        ts.abort = AbortGuard{&never_stop, false, {}, false};
        ts.clear_heuristics();

        int best_m = bb::ctz(bb::get_moves(P, O));
        const int sc = search_root(P, O, depth, ply, 0, cfg, ev, ts, best_m);
        out_nodes += ts.nodes;
        if (std::abs(sc) >= SCORE_ABORT) return false;
        out_score = std::clamp(sc, -SCORE_MAX, SCORE_MAX);
        return true;
    }

    // Calibrated-table iterative deepening 1..max_depth (used for two-stage d=11..14 calibration).
    void search_depths_for_mpc_with_table(uint64_t P, uint64_t O, int ply, int max_depth,
                                          float mpc_t_base,
                                          std::array<int, MpcTable::kMaxDepth + 1>& out_scores,
                                          std::array<bool, MpcTable::kMaxDepth + 1>& out_valid,
                                          uint64_t& out_nodes) noexcept {
        out_scores.fill(0);
        out_valid.fill(false);
        const int empties = 64 - bb::popcount(P | O);
        const int limit = std::min({max_depth, empties - 1, MpcTable::kMaxDepth});
        if (limit < 1 || bb::get_moves(P, O) == 0ULL) return;

        bump_generation();
        SearchConfig cfg{};
        cfg.max_depth = limit;
        cfg.endgame_exact_empties = 0;
        cfg.endgame_mpc_empties = 0;
        cfg.num_threads = 1;
        cfg.mpc_enabled = (mpc_ != nullptr);
        cfg.mpc_t_base = mpc_t_base;
        cfg.disable_lmr = true;
        const uint8_t mpc_lvl = resolve_midgame_mpc_level(cfg);

        Eval ev = base_eval_;
        ev.reset(P, O);

        detail::ThreadState ts{};
        ts.tid = 0;
        ts.nodes = 0;
        std::atomic<bool> never_stop{false};
        ts.abort = AbortGuard{&never_stop, false, {}, false};
        ts.clear_heuristics();

        int best_m = bb::ctz(bb::get_moves(P, O));
        for (int d = 1; d <= limit; ++d) {
            int sc = search_root(P, O, d, ply, mpc_lvl, cfg, ev, ts, best_m);
            if (std::abs(sc) >= SCORE_ABORT) break;
            out_scores[d] = std::clamp(sc, -SCORE_MAX, SCORE_MAX);
            out_valid[d] = true;
        }
        out_nodes += ts.nodes;
    }

    // Fast non-MPC full-width fixed-depth search (and optional midgame MPC probe for Endgame MPC calib).
    int search_fixed_depth_for_eg_calib(uint64_t P, uint64_t O, int ply, int depth,
                                        bool use_mpc, float mpc_t_base,
                                        uint64_t& out_nodes) noexcept {
        const int empties = 64 - bb::popcount(P | O);
        const int limit = std::clamp(depth, 1, std::max(1, empties - 1));
        if (bb::get_moves(P, O) == 0ULL) {
            Eval ev = base_eval_;
            ev.reset(P, O);
            return std::clamp<int>(ev.evaluate(P, O, ply).score, -SCORE_MAX, SCORE_MAX);
        }

        bump_generation();
        SearchConfig cfg{};
        cfg.max_depth = limit;
        cfg.endgame_exact_empties = 0;
        cfg.endgame_mpc_empties = 0;
        cfg.num_threads = 1;
        cfg.mpc_enabled = (use_mpc && mpc_ != nullptr);
        cfg.mpc_t_base = mpc_t_base;
        const uint8_t mpc_lvl = resolve_midgame_mpc_level(cfg);

        Eval ev = base_eval_;
        ev.reset(P, O);

        detail::ThreadState ts{};
        ts.tid = 0;
        ts.nodes = 0;
        std::atomic<bool> never_stop{false};
        ts.abort = AbortGuard{&never_stop, false, {}, false};
        ts.clear_heuristics();

        int best_m = bb::ctz(bb::get_moves(P, O));
        int score = std::clamp<int>(ev.evaluate(P, O, ply).score, -SCORE_MAX, SCORE_MAX);
        for (int d = 1; d <= limit; ++d) {
            int sc = search_root(P, O, d, ply, mpc_lvl, cfg, ev, ts, best_m);
            if (std::abs(sc) >= SCORE_ABORT) break;
            score = std::clamp(sc, -SCORE_MAX, SCORE_MAX);
        }
        out_nodes += ts.nodes;
        return score;
    }

    int search_fixed_depth_nompc(uint64_t P, uint64_t O, int ply, int depth,
                                 uint64_t& out_nodes) noexcept {
        return search_fixed_depth_for_eg_calib(P, O, ply, depth, false, 1.55f, out_nodes);
    }

    SearchResult search(uint64_t P, uint64_t O, int ply, const SearchConfig& cfg,
                        TreeStrapCollector* ts_collector = nullptr,
                        FastGateTraceCollector* fg_collector = nullptr) {
        bump_generation();
        stop_flag_.store(false, std::memory_order_relaxed);
        shared_in_ladder_.store(false, std::memory_order_relaxed);
        shared_ladder_stage_.store(-1, std::memory_order_relaxed);
        if (ts_collector != nullptr) ts_collector->clear_move();

        const int num_threads = std::max(1, cfg.num_threads);
        const auto start_tp = std::chrono::steady_clock::now();
        const bool has_deadline = (cfg.time_limit_ms > 0);
        auto deadline = start_tp + std::chrono::milliseconds(std::max(1, cfg.time_limit_ms));

        const int empties = 64 - bb::popcount(P | O);
        if (empties == 0) {
            int sc = final_disc_diff(P, O) * SCORE_UNIT;
            return SearchResult{MOVE_NONE, sc, 0, 1, true};
        }

        uint64_t root_moves = bb::get_moves(P, O);
        if (root_moves == 0ULL) {
            if (bb::get_moves(O, P) == 0ULL) {
                int sc = final_disc_diff(P, O) * SCORE_UNIT;
                return SearchResult{MOVE_NONE, sc, 0, 1, true};
            }
            if ((cfg.time_limit_ms > 0 || cfg.soft_time_limit_ms > 0) &&
                ts_collector == nullptr && fg_collector == nullptr) {
                return SearchResult{MOVE_PASS, 0, 1, 1, false};
            }
            // Forced pass: search opponent and negate result
            SearchResult opp = search(O, P, ply, cfg, ts_collector, fg_collector);
            opp.best_move = MOVE_PASS;
            opp.score = -opp.score;
            return opp;
        }
        if ((root_moves & (root_moves - 1)) == 0ULL &&
            (cfg.time_limit_ms > 0 || cfg.soft_time_limit_ms > 0)) {
            return SearchResult{bb::ctz(root_moves), 0, 1, 1, false};
        }

        // Initialize safe fallback before any depth completes (TT move or 1-ply eval best; never blind ctz)
        const bool st = (num_threads <= 1);
        Eval main_eval = base_eval_;
        main_eval.reset(P, O);
        SearchResult best_res{};
        int init_move = MOVE_NONE;
        {
            TTData init_td{};
            if (tt_probe_fast(hash_board(P, O), init_td, st) &&
                init_td.best_move < 64 && ((root_moves >> init_td.best_move) & 1ULL)) {
                init_move = static_cast<int>(init_td.best_move);
            } else {
                int best_1ply = -SCORE_INF;
                uint64_t rem_m = root_moves;
                while (rem_m) {
                    const int sq = bb::ctz(rem_m);
                    rem_m &= rem_m - 1;
                    const uint64_t fl = bb::calc_flip(P, O, sq);
                    const uint64_t cP = O ^ fl;
                    const uint64_t cO = P ^ fl ^ (1ULL << sq);
                    int sc = 0;
                    if (empties == 1) {
                        sc = final_disc_diff(cO, cP) * SCORE_UNIT;
                    } else {
                        const uint64_t cm = bb::get_moves(cP, cO);
                        if (cm == 0ULL && bb::get_moves(cO, cP) == 0ULL) {
                            sc = final_disc_diff(cO, cP) * SCORE_UNIT;
                        } else if (cm == 0ULL) {
                            main_eval.make_move(P, O, sq, fl);
                            main_eval.make_pass();
                            sc = main_eval.evaluate(cO, cP, ply + 1).score;
                            main_eval.unmake_pass();
                            main_eval.unmake_move(P, O, sq, fl);
                        } else {
                            main_eval.make_move(P, O, sq, fl);
                            sc = -main_eval.evaluate(cP, cO, ply + 1).score;
                            main_eval.unmake_move(P, O, sq, fl);
                        }
                    }
                    if (sc > best_1ply || init_move == MOVE_NONE) {
                        best_1ply = sc;
                        init_move = sq;
                    }
                }
            }
        }
        best_res.best_move = (init_move != MOVE_NONE) ? init_move : bb::ctz(root_moves);
        best_res.score = std::clamp<int>(main_eval.evaluate(P, O, ply).score, -SCORE_MAX, SCORE_MAX);
        best_res.completed_depth = 0;
        best_res.exact_endgame = false;

        const bool has_soft   = (cfg.soft_time_limit_ms > 0);
        double cur_soft_ms    = static_cast<double>(cfg.soft_time_limit_ms);
        const double hard_cap = has_deadline ? static_cast<double>(std::max(1, cfg.time_limit_ms))
                                             : (cur_soft_ms * 2.2);

        const bool ladder_timed = cfg.endgame_ladder && (has_soft || has_deadline);
        const int rem_for_sd = (cfg.remaining_game_ms > 0)
            ? cfg.remaining_game_ms
            : std::max(cfg.time_limit_ms, cfg.soft_time_limit_ms * 6);
        if (ply < last_real_mid_ply_) {
            last_real_mid_d_   = 0;
            last_real_mid_ms_  = 0.0;
            last_real_mid_ply_ = -1;
        }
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
                                       : std::min(cfg.max_depth, empties))));
        if ((exact_eg || ladder_stages) && empties <= 28 && ts_collector == nullptr && fg_collector == nullptr) {
            TTData root_td{};
            if (tt_probe_fast(hash_board(P, O), root_td, st) && root_td.is_exact &&
                root_td.mpc_level == 0 && root_td.depth >= empties) {
                if (root_td.score_lo == root_td.score_hi &&
                    root_td.best_move < 64 && ((root_moves >> root_td.best_move) & 1ULL)) {
                    best_res.best_move = static_cast<int>(root_td.best_move);
                    best_res.score = std::clamp(static_cast<int>(root_td.score_lo) * SCORE_UNIT, -SCORE_MAX, SCORE_MAX);
                    best_res.completed_depth = empties;
                    best_res.exact_endgame = true;
                    best_res.nodes = 1;
                    return best_res;
                }
                // Partial bound only (score_lo != score_hi): keep warmup & safety ladder; only seed best_move if legal.
                if (root_td.best_move < 64 && ((root_moves >> root_td.best_move) & 1ULL)) {
                    best_res.best_move = static_cast<int>(root_td.best_move);
                }
            }
        }
        const int target_depth = (exact_eg || wld_eg || sel_eg || ladder_stages) ? empties : warmup_depth;
        const int num_workers = num_threads - 1;
        if (num_workers > 0) {
            ensure_workers(num_workers);
            {
                std::lock_guard<std::mutex> lk(pool_mtx_);
                job_P_ = P;
                job_O_ = O;
                job_ply_ = ply;
                job_target_depth_ = target_depth;
                job_cfg_ = cfg;
                job_deadline_ = deadline;
                job_has_deadline_ = has_deadline;
                std::fill(worker_nodes_.begin(), worker_nodes_.end(), 0ULL);
                active_workers_ = num_workers;
                ++job_epoch_;
            }
            pool_cv_.notify_all();
        }

        detail::ThreadState main_ts{};
        main_ts.tid = 0;
        main_ts.nodes = 0;
        main_ts.abort = AbortGuard{&stop_flag_, has_deadline, deadline, true};
        main_ts.fg_collector = fg_collector;
        main_ts.clear_heuristics();
        main_ts.cmh_scale_q4 = (cfg.cmh_scale > 0.0f)
            ? static_cast<int32_t>(std::lround(static_cast<double>(cfg.cmh_scale) * 16.0)) : 0;
        if (cfg.use_local_tt && (exact_eg || wld_eg || sel_eg || ladder_stages || empties <= MpcTable::kEgMpcMaxEmpties)) {
            if (!main_local_tt_) main_local_tt_ = std::make_unique<LocalEndgameTT>();
            main_ts.local_tt = main_local_tt_.get();
        }
        if (cfg.use_corr_hist) {
            if (!main_corr_hist_) main_corr_hist_ = std::make_unique<detail::CorrectionHistory>();
            main_ts.corr_hist = main_corr_hist_.get();
            main_ts.corr_scale_q8 = static_cast<int32_t>(std::lround(static_cast<double>(cfg.corr_hist_scale) * 256.0));
        }

        const uint8_t mpc_lvl = resolve_midgame_mpc_level(cfg);
        const bool midgame_id = (!exact_eg && !wld_eg && !sel_eg && !ladder_stages);
        const bool use_d2_step = (midgame_id && ts_collector == nullptr && fg_collector == nullptr && warmup_depth >= 5);
        int start_d = 1;
        int inh_tt_d = 0;
        if (ladder_stages && warmup_depth > 0) {
            start_d = (warmup_depth & 1) ? 1 : 2;
        } else if (use_d2_step) {
            start_d = has_soft ? 2 : ((warmup_depth & 1) ? 1 : 2);
        }
        if (midgame_id && ts_collector == nullptr && fg_collector == nullptr && warmup_depth >= 6) {
            TTData root_td{};
            if (tt_probe_fast(hash_board(P, O), root_td, st) &&
                !root_td.is_exact &&
                root_td.mpc_level <= mpc_lvl &&
                root_td.depth >= 6 &&
                root_td.score_lo == root_td.score_hi &&
                root_td.best_move < 64 && ((root_moves >> root_td.best_move) & 1ULL)) {
                best_res.best_move = static_cast<int>(root_td.best_move);
                best_res.score = std::clamp<int>(root_td.score_lo, -SCORE_MAX, SCORE_MAX);
                const int inh_d = std::min(warmup_depth, static_cast<int>(root_td.depth));
                inh_tt_d = inh_d;
                start_d = std::max(4, std::min(warmup_depth, inh_d - 4));
                if (use_d2_step && has_soft) {
                    if ((start_d & 1) != 0) start_d = std::max(2, start_d - 1);
                } else if (!has_soft && ((warmup_depth - start_d) & 1) != 0 && start_d > 1) {
                    --start_d;
                }
            }
        }

        int prev_move  = best_res.best_move;
        int prev_score = best_res.score;
        int last_dscore = 0;
        bool has_prev_iter = false;
        int stable_cnt = 0;
        bool extended  = false;
        int  crisis_level = 0;
        double cur_hard_ms = hard_cap;
        const double base_soft_ms = cur_soft_ms;
        double prev_iter_ms = 0.0;
        bool prev_iter_real = false;
        int prev_step = 0;
        double ebf_2ply = 5.0;

        auto maybe_extend_midgame_crisis = [&](double soft_mult, bool allow_hard_bump) noexcept {
            if (!midgame_id || !has_soft) return;
            double safe_rem_floor = hard_cap;
            if (cfg.remaining_game_ms > 0) {
                int floor_rem = 0;
                if (cfg.tm_eg_reserve_ms > 0) {
                    const int usable_rem = std::max(5, cfg.remaining_game_ms - std::min(15, std::max(0, cfg.remaining_game_ms / 32)));
                    floor_rem = eg_reserve_floor_ms(empties, usable_rem, cfg.tm_eg_reserve_ms);
                }
                safe_rem_floor = std::max(hard_cap, static_cast<double>(cfg.remaining_game_ms) - std::max(80.0, static_cast<double>(floor_rem)));
            }
            const double rem_frac_cap = (cfg.remaining_game_ms > 0)
                ? (static_cast<double>(cfg.remaining_game_ms) * 0.28)
                : hard_cap;
            const double hard_crisis = std::min({
                std::min(base_soft_ms * 2.6, hard_cap * 1.4),
                rem_frac_cap,
                safe_rem_floor
            });
            const double max_soft = std::max(hard_cap, hard_crisis);
            const double next_soft = std::min(max_soft, base_soft_ms * soft_mult);
            if (next_soft > cur_soft_ms) {
                cur_soft_ms = next_soft;
            }
            if (allow_hard_bump && has_deadline && hard_crisis > cur_hard_ms + 5.0) {
                cur_hard_ms = hard_crisis;
                deadline = start_tp + std::chrono::milliseconds(
                    std::max(1, static_cast<int>(std::lround(cur_hard_ms)))
                );
                main_ts.abort.deadline = deadline;
            }
        };

        for (int d = start_d; d <= warmup_depth; ) {
            const uint64_t iter_nodes_before = main_ts.nodes;
            const auto iter_t0 = std::chrono::steady_clock::now();
            if ((d > start_d || best_res.completed_depth > 0) && has_deadline && iter_t0 >= deadline) {
                stop_flag_.store(true, std::memory_order_relaxed);
                break;
            }
            int iter_move = best_res.best_move;
            bool iter_easy_move = false;
            double iter_pv_share = 1.0;
            bool iter_asp_fail_low = false;
            const bool collect_here = (!exact_eg && !wld_eg && !sel_eg && !ladder_stages && ts_collector != nullptr && d == target_depth);
            if (collect_here) {
                ts_collector->reset_move(hash_board(P, O));
                main_ts.ts_collector = ts_collector;
            }
            int sc = 0;
            if (d >= 7 && has_prev_iter && !exact_eg && !wld_eg && !sel_eg && !ladder_stages && !collect_here &&
                std::abs(best_res.score) < SCORE_MAX - 512) {
                int delta;
                if (last_dscore > 96) {
                    delta = std::clamp(last_dscore + 64, 112, 256);
                } else {
                    delta = (stable_cnt >= 1 && d >= 10) ? 96 : 128;
                }
                int aw_a  = std::max(-SCORE_INF, best_res.score - delta);
                int aw_b  = std::min( SCORE_INF, best_res.score + delta);
                while (true) {
                    iter_move = best_res.best_move;
                    iter_easy_move = false;
                    sc = search_root_window(P, O, d, aw_a, aw_b, ply, mpc_lvl, cfg, main_eval, main_ts,
                                            iter_move, &iter_easy_move, SCORE_INF, &iter_pv_share);
                    if (std::abs(sc) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) break;
                    if (sc <= aw_a && aw_a > -SCORE_INF) {
                        iter_asp_fail_low = true;
                        const auto now_fl = std::chrono::steady_clock::now();
                        const double el_fl = std::chrono::duration<double, std::milli>(now_fl - start_tp).count();
                        if (has_soft && d >= 10 && el_fl >= cur_soft_ms * 0.60) {
                            const bool allow_hb = (d > inh_tt_d && sc <= best_res.score - 192);
                            maybe_extend_midgame_crisis(1.80, allow_hb);
                        }
                        delta = std::max(delta * 2, 256);
                        aw_a = (delta >= SCORE_MAX) ? -SCORE_INF : std::max(-SCORE_INF, sc - delta);
                    } else if (sc >= aw_b && aw_b < SCORE_INF) {
                        delta = std::max(delta * 2, 256);
                        aw_b = (delta >= SCORE_MAX) ? SCORE_INF : std::min(SCORE_INF, sc + delta);
                    } else {
                        break;
                    }
                }
            } else {
                sc = search_root(P, O, d, ply, mpc_lvl, cfg, main_eval, main_ts,
                                 iter_move, &iter_easy_move, SCORE_INF, &iter_pv_share);
            }
            if (collect_here) {
                main_ts.ts_collector = nullptr;
            }
            if (std::abs(sc) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                stop_flag_.store(true, std::memory_order_relaxed);
                if (ts_collector != nullptr) ts_collector->clear_move();
                break;
            }
            const auto iter_t1 = std::chrono::steady_clock::now();
            const uint64_t iter_nodes = main_ts.nodes - iter_nodes_before;
            const double iter_ms = std::chrono::duration<double, std::milli>(iter_t1 - iter_t0).count();
            const double elapsed_ms = std::chrono::duration<double, std::milli>(iter_t1 - start_tp).count();
            double ebf = 2.5;
            if (use_d2_step) {
                if (d > inh_tt_d && iter_nodes >= 120000ULL) {
                    if (prev_step == 2 && d >= 6 && prev_iter_ms >= 0.5 && prev_iter_real) {
                        const double obs_ebf = std::clamp(iter_ms / std::max(0.5, prev_iter_ms), 3.2, 13.0);
                        ebf_2ply = (obs_ebf > ebf_2ply)
                            ? (0.30 * ebf_2ply + 0.70 * obs_ebf)
                            : (0.70 * ebf_2ply + 0.30 * obs_ebf);
                    }
                    last_real_mid_d_   = d;
                    last_real_mid_ms_  = iter_ms;
                    last_real_mid_ply_ = ply;
                    prev_iter_real     = true;
                } else {
                    prev_iter_real = false;
                }
            } else {
                ebf = (d <= 3 || prev_iter_ms < 0.5)
                    ? 2.5
                    : std::clamp(iter_ms / std::max(0.5, prev_iter_ms), 1.8, 3.8);
            }
            prev_iter_ms = iter_ms;

            best_res.best_move = iter_move;
            best_res.score = std::clamp(sc, -SCORE_MAX, SCORE_MAX);
            best_res.completed_depth = d;
            if (exact_eg && d >= empties) {
                best_res.exact_endgame = true;
                break;
            }

            if (d >= 2) {
                const int score_diff = std::abs(best_res.score - prev_score);
                const bool move_changed  = has_prev_iter && (iter_move != prev_move);
                const bool score_dropped = has_prev_iter && (best_res.score <= prev_score - 128);
                const bool score_osc     = has_prev_iter && (score_diff >= 160);
                const bool contested_pv  = (d >= 10 && iter_pv_share < 0.55 && elapsed_ms >= cur_soft_ms * 0.65);
                if (move_changed || score_dropped || score_osc || iter_asp_fail_low) {
                    stable_cnt = 0;
                    if (midgame_id && has_soft && d >= 10) {
                        const int sig_cnt = (move_changed ? 1 : 0) + ((score_dropped || iter_asp_fail_low) ? 1 : 0)
                                          + (score_osc ? 1 : 0) + (contested_pv ? 1 : 0);
                        if (sig_cnt > crisis_level) {
                            crisis_level = sig_cnt;
                            const double mult = (sig_cnt >= 2) ? 1.85 : 1.45;
                            const bool allow_hb = (d > inh_tt_d) && (move_changed || score_dropped);
                            maybe_extend_midgame_crisis(mult, allow_hb);
                        }
                    } else if (has_soft && !extended && (move_changed || score_dropped)) {
                        cur_soft_ms = std::min(hard_cap, cur_soft_ms * 1.45);
                        extended = true;
                    }
                } else if (contested_pv && midgame_id && has_soft) {
                    stable_cnt = 0;
                    if (crisis_level < 1) {
                        crisis_level = 1;
                        maybe_extend_midgame_crisis(1.40, false);
                    }
                } else if (score_diff <= 64) {
                    ++stable_cnt;
                } else {
                    stable_cnt = 0;
                }
            }
            last_dscore = has_prev_iter ? std::abs(best_res.score - prev_score) : 0;
            has_prev_iter = true;
            prev_move  = iter_move;
            prev_score = best_res.score;

            int next_d = d + 1;
            if (ladder_stages) {
                next_d = d + 2;
                const double warmup_cap_ms = (empties <= 20)
                    ? 6.0
                    : (empties == 21
                           ? 10.0
                           : (empties == 22
                                  ? 15.0
                                  : std::max(20.0, cur_soft_ms * 0.35)));
                if (d < warmup_depth && has_soft && elapsed_ms >= warmup_cap_ms) {
                    break;
                }
            } else if (use_d2_step) {
                if (has_soft) {
                    if (d < warmup_depth) {
                        const double eff_soft_ms = cur_soft_ms;
                        if (d >= 10 && stable_cnt >= 2 && elapsed_ms >= cur_soft_ms * 0.45 &&
                            (std::abs(best_res.score) >= 2560 ||
                             is_root_move_clear_gap(P, O, ply, best_res.best_move, best_res.score,
                                                    d, 192, mpc_lvl, cfg, main_eval, main_ts))) {
                            break;
                        }
                        if (elapsed_ms >= eff_soft_ms) {
                            break;
                        }
                        if (d >= 4) {
                            double eff_iter_ms = iter_ms;
                            if (d <= inh_tt_d && last_real_mid_d_ > 0 && last_real_mid_ms_ > 0.0) {
                                const double est_ms = std::clamp(
                                    last_real_mid_ms_ * std::pow(std::sqrt(ebf_2ply), static_cast<double>(d - last_real_mid_d_)),
                                    0.5, 400.0
                                );
                                eff_iter_ms = std::max(iter_ms, est_ms * 0.70);
                            }
                            const double pred_2ply = ebf_2ply * eff_iter_ms;
                            const double pred_coef = (cfg.tm_pred_2ply_coef != 0.85f)
                                ? static_cast<double>(cfg.tm_pred_2ply_coef) : 0.85;
                            if (elapsed_ms >= 0.35 * eff_soft_ms &&
                                (elapsed_ms + pred_coef * pred_2ply > eff_soft_ms ||
                                 (has_deadline && elapsed_ms + 1.20 * pred_2ply > cur_hard_ms))) {
                                break;
                            }
                            next_d = std::min(warmup_depth, d + 2);
                        } else {
                            next_d = std::min(warmup_depth, d + 2);
                        }
                    }
                } else {
                    next_d = d + 2;
                }
            } else {
                if (has_soft && !exact_eg && !wld_eg && !sel_eg && !ladder_stages && d < warmup_depth) {
                    double eff_soft_ms = cur_soft_ms;
                    if (d >= 8 && stable_cnt >= 2 && (iter_easy_move || std::abs(best_res.score) >= 2560)) {
                        eff_soft_ms = cur_soft_ms * 0.50;
                    }
                    if (elapsed_ms >= eff_soft_ms ||
                        (d >= 4 && (elapsed_ms + 0.50 * (ebf * iter_ms) > eff_soft_ms))) {
                        break;
                    }
                }
            }
            prev_step = next_d - d;
            d = next_d;
        }

        // E7-C: Edax 4.7 root.c L809-819 skip-level endgame ladder + 50% time borrowing on Exact
        if (ladder_stages && !best_res.exact_endgame && !stop_flag_.load(std::memory_order_relaxed)) {
            const bool has_eg_mpc = (cfg.mpc_enabled && mpc_ != nullptr &&
                                     mpc_->has_eg_entries() && empties <= MpcTable::kEgMpcMaxEmpties);
            if (cfg.eg_wld_first && has_eg_mpc && empties >= 23 && empties <= 28) {
                // E37-A2: WLD-first progressive selectivity + soft-budget-protected bounded margin decider for 23..28e
                std::vector<uint8_t> wld_tiers;
                if (empties >= 27) {
                    wld_tiers = {5, 4, 3};
                } else if (empties >= 25) {
                    wld_tiers = {5, 4, 3, 2};
                } else {
                    wld_tiers = {5, 3, 2, kLadderStageWld};
                }
                auto wld_kappa = [](uint8_t cur_lvl, uint8_t nxt_lvl) constexpr noexcept -> double {
                    if (cur_lvl == 5 && nxt_lvl == 4) return 1.80;
                    if (cur_lvl == 4 && nxt_lvl == 3) return 2.20;
                    if (cur_lvl == 5 && nxt_lvl == 3) return 2.80;
                    if (cur_lvl == 3 && nxt_lvl == 2) return 2.60;
                    if (cur_lvl == 2 && nxt_lvl == kLadderStageWld) return 2.60;
                    return 2.40;
                };
                const double kappa_scale = (cfg.eg_ladder_kappa_scale != 1.0f)
                    ? static_cast<double>(cfg.eg_ladder_kappa_scale) : 1.0;

                SearchConfig ladder_cfg = cfg;
                ladder_cfg.endgame_mpc_empties    = std::max(cfg.endgame_mpc_empties, empties);
                ladder_cfg.multi_stage_mpc        = true;
                ladder_cfg.endgame_exact_empties  = std::min(cfg.endgame_exact_empties, cfg.endgame_mpc_leaf_exact);

                bool have_wld = false;
                int cur_wld = 0;
                int prev_wld = 0;
                int wld_stable = 0;
                uint8_t best_proven_lvl = 5;
                double last_wld_dt_ms = 0.0;

                shared_in_ladder_.store(true, std::memory_order_relaxed);
                for (size_t si = 0; si < wld_tiers.size(); ++si) {
                    if (stop_flag_.load(std::memory_order_relaxed) ||
                        (has_deadline && std::chrono::steady_clock::now() >= deadline)) {
                        stop_flag_.store(true, std::memory_order_relaxed);
                        break;
                    }
                    shared_ladder_stage_.store(static_cast<int>(si), std::memory_order_relaxed);
                    const uint8_t st_lvl = wld_tiers[si];
                    const auto st_t0 = std::chrono::steady_clock::now();
                    int wld_c = 0;
                    int wld_mv = best_res.best_move;
                    int wld_sc = best_res.score;
                    const int guess_disc = have_wld ? (cur_wld * 2) : floor_div128(best_res.score);
                    const bool ok = probe_sel_eg_wld(
                        P, O, empties, ply, st_lvl, guess_disc, ladder_cfg,
                        main_eval, main_ts, wld_c, wld_mv, wld_sc, true
                    );
                    if (!ok || stop_flag_.load(std::memory_order_relaxed)) {
                        // Preserve partial draw-or-better proof if probe 1 succeeded before probe 2 aborted
                        if (wld_mv >= 0 && wld_mv < 64 && ((root_moves >> wld_mv) & 1ULL) &&
                            wld_mv != best_res.best_move) {
                            best_res.best_move = wld_mv;
                            best_res.score = std::clamp(wld_sc, -SCORE_MAX, SCORE_MAX);
                        }
                        break;
                    }
                    best_proven_lvl = st_lvl;
                    if (have_wld && wld_c == prev_wld) {
                        ++wld_stable;
                    } else {
                        wld_stable = 0;
                    }
                    prev_wld = wld_c;
                    cur_wld = wld_c;
                    have_wld = true;
                    if (wld_c >= 0 && wld_mv >= 0 && wld_mv < 64 && ((root_moves >> wld_mv) & 1ULL)) {
                        best_res.best_move = wld_mv;
                    }
                    best_res.score = std::clamp(wld_sc, -SCORE_MAX, SCORE_MAX);
                    best_res.completed_depth = empties;
                    best_res.exact_endgame = false;

                    const auto st_t1 = std::chrono::steady_clock::now();
                    last_wld_dt_ms = std::chrono::duration<double, std::milli>(st_t1 - st_t0).count();
                    if (si + 1 < wld_tiers.size()) {
                        const double elapsed_ms = std::chrono::duration<double, std::milli>(st_t1 - start_tp).count();
                        double t_soft_wld = cur_soft_ms * 0.60; // Protect clock for Phase C and 22..20e exact solve
                        if (cur_wld == -1 && (empties >= 27 ? (st_lvl <= 4) : (st_lvl <= 3))) {
                            t_soft_wld *= 0.70; // 0.42 * cur_soft_ms: shift earlier to Phase C min-loss search
                        } else if (cur_wld >= 0 && st_lvl <= 3 && wld_stable >= 2) {
                            t_soft_wld *= 0.85;
                        }
                        const double kappa = wld_kappa(st_lvl, wld_tiers[si + 1]) * kappa_scale;
                        if (has_soft && elapsed_ms + kappa * last_wld_dt_ms > t_soft_wld) {
                            break;
                        }
                    }
                }
                // Phase C: safe-gated bounded margin decider (skip draw to bank clock for 22->20e)
                if (have_wld && !stop_flag_.load(std::memory_order_relaxed)) {
                    const uint8_t ref_lvl = (best_proven_lvl == kLadderStageWld)
                        ? static_cast<uint8_t>(2) : best_proven_lvl;
                    const auto phc_now = std::chrono::steady_clock::now();
                    const double elapsed_ms = std::chrono::duration<double, std::milli>(phc_now - start_tp).count();
                    const auto soft_tp = start_tp + std::chrono::milliseconds(
                        std::max(1, static_cast<int>(std::lround(cur_soft_ms)))
                    );
                    if (cur_wld == +1) {
                        if (!has_soft ||
                            (elapsed_ms < cur_soft_ms * 0.78 &&
                             elapsed_ms + 0.75 * last_wld_dt_ms <= cur_soft_ms * 1.05)) {
                            (void)run_sel_eg_nws_bounded(
                                P, O, empties, ply, ref_lvl, ladder_cfg, main_eval, main_ts,
                                best_res.best_move, best_res.score, best_res.completed_depth,
                                true, 2, 64, true, false, 3, has_soft, soft_tp
                            );
                        }
                    } else if (cur_wld == -1) {
                        if (!has_soft || elapsed_ms < cur_soft_ms * 0.90) {
                            uint8_t lose_lvl = ref_lvl;
                            if (has_soft && elapsed_ms + last_wld_dt_ms > cur_soft_ms && lose_lvl < 4) {
                                lose_lvl = static_cast<uint8_t>(lose_lvl + 1);
                            }
                            (void)run_sel_eg_nws_bounded(
                                P, O, empties, ply, lose_lvl, ladder_cfg, main_eval, main_ts,
                                best_res.best_move, best_res.score, best_res.completed_depth,
                                true, -64, -2, false, true, 3, has_soft, soft_tp
                            );
                        }
                    }
                }
            } else {
            std::vector<uint8_t> stages = build_eg_ladder_stages(empties, has_eg_mpc, rem_for_sd);

            auto next_kappa = [&](uint8_t cur_lvl, uint8_t nxt_lvl) noexcept -> double {
                if (cur_lvl == 5 && nxt_lvl == 4) return 1.65;
                if (cur_lvl == 4 && nxt_lvl == 3) return 1.95;
                if (cur_lvl == 5 && nxt_lvl == 3) return 2.60;
                if (cur_lvl == 3 && nxt_lvl == 2) return 2.40;
                if (cur_lvl == 3 && nxt_lvl == kLadderStageWld) return 2.20;
                if (cur_lvl == 3 && nxt_lvl == kLadderStageExact) return 3.80;
                if (cur_lvl == 2 && nxt_lvl == kLadderStageWld) return (empties >= 23) ? static_cast<double>(cfg.eg_wld_23_24_kappa) : 1.80;
                if (cur_lvl == kLadderStageWld && nxt_lvl == kLadderStageExact) return 2.80;
                if (cur_lvl == 2 && nxt_lvl == 1) return 2.25;
                if (cur_lvl == 2 && nxt_lvl == kLadderStageExact) return 4.50;
                return 3.38;
            };

            SearchConfig ladder_cfg = cfg;
            ladder_cfg.endgame_mpc_empties    = std::max(cfg.endgame_mpc_empties, empties);
            ladder_cfg.multi_stage_mpc        = true;
            ladder_cfg.endgame_exact_empties  = std::min(cfg.endgame_exact_empties, cfg.endgame_mpc_leaf_exact);

            SearchConfig exact_cfg = cfg;
            exact_cfg.endgame_exact_empties = std::max(cfg.endgame_exact_empties, empties);

            int eg_prev_move  = best_res.best_move;
            int eg_prev_score = best_res.score;
            int eg_stable_cnt = 0;
            bool exact_borrowed = false;

            shared_in_ladder_.store(true, std::memory_order_relaxed);
            for (size_t si = 0; si < stages.size(); ++si) {
                if (stop_flag_.load(std::memory_order_relaxed) ||
                    (has_deadline && std::chrono::steady_clock::now() >= deadline)) {
                    stop_flag_.store(true, std::memory_order_relaxed);
                    break;
                }
                shared_ladder_stage_.store(static_cast<int>(si), std::memory_order_relaxed);
                const uint8_t st_lvl = stages[si];
                const auto st_t0 = std::chrono::steady_clock::now();
                bool ok = false;
                if (st_lvl == kLadderStageExact) {
                    // Edax root.c L816: borrow up to 50% of remaining game time when entering 100% Exact
                    if (has_deadline && !exact_borrowed &&
                        cfg.remaining_game_ms > cfg.time_limit_ms &&
                        can_borrow_exact(empties, rem_for_sd, cfg.eg_borrow_scale)) {
                        const double borrow_ms = exact_borrow_budget_ms(empties, rem_for_sd, hard_cap);
                        deadline = start_tp + std::chrono::milliseconds(
                            std::max(1, static_cast<int>(std::lround(borrow_ms)))
                        );
                        main_ts.abort.deadline = deadline;
                        exact_borrowed = true;
                    }
                    int iter_move = best_res.best_move;
                    int sc = search_root(P, O, empties, ply, 0, exact_cfg, main_eval, main_ts, iter_move, nullptr, best_res.score);
                    if (std::abs(sc) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                        // Partial proof commit: preserve proven winning/non-losing move on SCORE_ABORT
                        if (iter_move >= 0 && iter_move < 64 && ((root_moves >> iter_move) & 1ULL)) {
                            best_res.best_move = iter_move;
                        }
                        stop_flag_.store(true, std::memory_order_relaxed);
                        break;
                    }
                    best_res.best_move = iter_move;
                    best_res.score = std::clamp(sc, -SCORE_MAX, SCORE_MAX);
                    best_res.completed_depth = empties;
                    best_res.exact_endgame = true;
                    ok = true;
                } else if (st_lvl == kLadderStageWld) {
                    const uint8_t parity = compute_parity(P, O);
                    const int guess_disc = floor_div128(best_res.score);
                    auto run_wld_win = [&](int a_w, int b_w, int& out_mv) noexcept -> int {
                        return st
                            ? detail::solve_endgame_root_window_abort<true>(
                                  P, O, a_w, b_w, parity, empties, tt_, gen_, out_mv,
                                  main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get())
                            : detail::solve_endgame_root_window_abort<false>(
                                  P, O, a_w, b_w, parity, empties, tt_, gen_, out_mv,
                                  main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get());
                    };
                    if (guess_disc >= 0) {
                        int mv1 = best_res.best_move;
                        const int sc1 = run_wld_win(0, 1, mv1);
                        if (std::abs(sc1) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                            stop_flag_.store(true, std::memory_order_relaxed);
                            break;
                        }
                        if (sc1 >= 1) {
                            if (mv1 >= 0 && mv1 < 64 && ((root_moves >> mv1) & 1ULL)) best_res.best_move = mv1;
                            best_res.score = std::max(best_res.score, std::clamp(sc1 * SCORE_UNIT, SCORE_UNIT, SCORE_MAX));
                            best_res.completed_depth = empties;
                            ok = true;
                        } else {
                            int mv2 = best_res.best_move;
                            const int sc2 = run_wld_win(-1, 0, mv2);
                            if (std::abs(sc2) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                                stop_flag_.store(true, std::memory_order_relaxed);
                                break;
                            }
                            if (sc2 >= 0) {
                                if (mv2 >= 0 && mv2 < 64 && ((root_moves >> mv2) & 1ULL)) best_res.best_move = mv2;
                                best_res.score = 0;
                                best_res.completed_depth = empties;
                            } else {
                                best_res.score = std::min(best_res.score, std::clamp(sc2 * SCORE_UNIT, -SCORE_MAX, -SCORE_UNIT));
                            }
                            ok = true;
                        }
                    } else {
                        int mv1 = best_res.best_move;
                        const int sc1 = run_wld_win(-1, 0, mv1);
                        if (std::abs(sc1) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                            stop_flag_.store(true, std::memory_order_relaxed);
                            break;
                        }
                        if (sc1 <= -1) {
                            best_res.score = std::min(best_res.score, std::clamp(sc1 * SCORE_UNIT, -SCORE_MAX, -SCORE_UNIT));
                            ok = true;
                        } else {
                            if (mv1 >= 0 && mv1 < 64 && ((root_moves >> mv1) & 1ULL)) best_res.best_move = mv1;
                            int mv2 = best_res.best_move;
                            const int sc2 = run_wld_win(0, 1, mv2);
                            if (std::abs(sc2) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                                stop_flag_.store(true, std::memory_order_relaxed);
                                break;
                            }
                            if (sc2 >= 1) {
                                if (mv2 >= 0 && mv2 < 64 && ((root_moves >> mv2) & 1ULL)) best_res.best_move = mv2;
                                best_res.score = std::max(best_res.score, std::clamp(sc2 * SCORE_UNIT, SCORE_UNIT, SCORE_MAX));
                            } else {
                                best_res.score = 0;
                            }
                            best_res.completed_depth = empties;
                            ok = true;
                        }
                    }
                    best_res.exact_endgame = false;
                } else {
                    ok = run_sel_eg_nws(
                        P, O, empties, ply, st_lvl, ladder_cfg, main_eval, main_ts,
                        best_res.best_move, best_res.score, best_res.completed_depth, true
                    );
                    if (!ok || stop_flag_.load(std::memory_order_relaxed)) {
                        break;
                    }
                    best_res.exact_endgame = false;
                }
                const auto st_t1 = std::chrono::steady_clock::now();
                const double dt_s = std::chrono::duration<double, std::milli>(st_t1 - st_t0).count();

                if (si > 0) {
                    if (best_res.best_move == eg_prev_move && std::abs(best_res.score - eg_prev_score) <= 128) {
                        ++eg_stable_cnt;
                    } else {
                        eg_stable_cnt = 0;
                    }
                }
                eg_prev_move  = best_res.best_move;
                eg_prev_score = best_res.score;

                // Edax root.c L812-814: jump straight to 100% Exact on wipeout (if Exact is in stages), or skip intermediate MPC stages when exact-solvable
                if (st_lvl != kLadderStageExact && st_lvl != kLadderStageWld &&
                    si + 1 < stages.size() && stages[si + 1] != kLadderStageExact) {
                    if (std::abs(best_res.score) >= SCORE_MAX && stages.back() == kLadderStageExact) {
                        si = stages.size() - 2; // next loop iteration runs stages.back() == 0
                    } else if (st_lvl > 3 && can_borrow_exact(empties, rem_for_sd, cfg.eg_borrow_scale)) {
                        for (size_t k = si + 1; k + 1 < stages.size(); ++k) {
                            if (stages[k] == 3) {
                                si = k - 1;
                                break;
                            }
                        }
                    }
                }

                if (si + 1 < stages.size()) {
                    const uint8_t nxt_lvl = stages[si + 1];
                    const double elapsed_ms = std::chrono::duration<double, std::milli>(st_t1 - start_tp).count();
                    const double rem_after = std::max(0.0, static_cast<double>(rem_for_sd) - elapsed_ms);
                    const bool borrow_ok = can_borrow_exact(empties, rem_for_sd, cfg.eg_borrow_scale);
                    if (nxt_lvl == 0) {
                        // Direct jump to 100% Exact: disable 0.72 shrinkage and permit entry when borrow-solvable
                        const double min_rem_direct = (empties <= 18) ? 40.0
                            : ((empties == 19) ? 80.0 : 140.0);
                        if (borrow_ok && rem_after >= min_rem_direct) {
                            continue;
                        }
                        const double t_soft_eg = borrow_ok
                            ? std::max(cur_soft_ms, hard_cap * 0.85)
                            : cur_soft_ms;
                        const double kappa_scale = (cfg.eg_ladder_kappa_scale != 1.0f)
                            ? static_cast<double>(cfg.eg_ladder_kappa_scale) : 1.0;
                        const double kappa = next_kappa(st_lvl, 0) * kappa_scale;
                        if (elapsed_ms + kappa * dt_s > t_soft_eg) {
                            break;
                        }
                    } else {
                        double t_soft_eg = borrow_ok
                            ? std::max(cur_soft_ms, hard_cap * 0.85)
                            : cur_soft_ms;
                        if (st_lvl <= 3 && eg_stable_cnt >= 2) {
                            t_soft_eg *= 0.72;
                        }
                        const double kappa_scale = (cfg.eg_ladder_kappa_scale != 1.0f)
                            ? static_cast<double>(cfg.eg_ladder_kappa_scale) : 1.0;
                        const double kappa = next_kappa(st_lvl, nxt_lvl) * kappa_scale;
                        if (elapsed_ms + kappa * dt_s > t_soft_eg) {
                            break;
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
        bool eg_safety_stop = false;
        if (do_eg_safety && !best_res.exact_endgame && !stop_flag_.load(std::memory_order_relaxed)) {
            if (has_deadline && std::chrono::steady_clock::now() >= deadline) {
                stop_flag_.store(true, std::memory_order_relaxed);
            } else {
                SearchConfig safety_cfg = cfg;
                safety_cfg.endgame_mpc_empties = std::max(cfg.endgame_mpc_empties, empties);
                safety_cfg.endgame_exact_empties = std::min(cfg.endgame_exact_empties, cfg.endgame_mpc_leaf_exact);
                safety_cfg.multi_stage_mpc     = true;
                const bool s_ok = run_sel_eg_nws(
                    P, O, empties, ply, 4, safety_cfg, main_eval, main_ts,
                    best_res.best_move, best_res.score, best_res.completed_depth, true
                );
                if (s_ok && !stop_flag_.load(std::memory_order_relaxed)) {
                    const auto now_tp = std::chrono::steady_clock::now();
                    const double elapsed_ms = std::chrono::duration<double, std::milli>(now_tp - start_tp).count();
                    const double rem_hard_ms = has_deadline
                        ? std::chrono::duration<double, std::milli>(deadline - now_tp).count()
                        : 1e9;
                    if ((has_soft && elapsed_ms >= cur_soft_ms * 0.85) ||
                        (has_deadline && rem_hard_ms < 40.0)) {
                        eg_safety_stop = true;
                    }
                }
            }
        }

        if (!ladder_stages && !eg_safety_stop && exact_eg && !best_res.exact_endgame && !stop_flag_.load(std::memory_order_relaxed)) {
            if (has_deadline && std::chrono::steady_clock::now() >= deadline) {
                stop_flag_.store(true, std::memory_order_relaxed);
            } else {
                int iter_move = best_res.best_move;
                SearchConfig exact_cfg = cfg;
                exact_cfg.endgame_exact_empties = std::max(cfg.endgame_exact_empties, empties);
                int sc = search_root(P, O, empties, ply, 0, exact_cfg, main_eval, main_ts, iter_move, nullptr, best_res.score);
                if (std::abs(sc) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                    if (iter_move >= 0 && iter_move < 64 && ((root_moves >> iter_move) & 1ULL)) {
                        best_res.best_move = iter_move;
                    }
                    stop_flag_.store(true, std::memory_order_relaxed);
                } else {
                    best_res.best_move = iter_move;
                    best_res.score = std::clamp(sc, -SCORE_MAX, SCORE_MAX);
                    best_res.completed_depth = empties;
                    best_res.exact_endgame = true;
                }
            }
        } else if (!ladder_stages && !eg_safety_stop && !exact_eg) {
            bool wld_resolved = false;
            if (wld_eg && !stop_flag_.load(std::memory_order_relaxed)) {
                if (has_deadline && std::chrono::steady_clock::now() >= deadline) {
                    stop_flag_.store(true, std::memory_order_relaxed);
                } else {
                    const uint8_t parity = compute_parity(P, O);
                    if (best_res.score >= 0) {
                        int mv1 = best_res.best_move;
                        int sc1 = (cfg.num_threads <= 1)
                            ? detail::solve_endgame_root_window_abort<true>(
                                  P, O, 0, 1, parity, empties, tt_, gen_, mv1,
                                  main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get())
                            : detail::solve_endgame_root_window_abort<false>(
                                  P, O, 0, 1, parity, empties, tt_, gen_, mv1,
                                  main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get());
                        if (std::abs(sc1) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                            stop_flag_.store(true, std::memory_order_relaxed);
                        } else if (sc1 >= 1) {
                            if (mv1 >= 0 && mv1 < 64 && ((root_moves >> mv1) & 1ULL)) best_res.best_move = mv1;
                            best_res.score = std::clamp(sc1 * SCORE_UNIT, SCORE_UNIT, SCORE_MAX);
                            best_res.completed_depth = empties;
                            best_res.exact_endgame = false;
                            wld_resolved = true;
                        } else {
                            int mv2 = best_res.best_move;
                            int sc2 = (cfg.num_threads <= 1)
                                ? detail::solve_endgame_root_window_abort<true>(
                                      P, O, -1, 0, parity, empties, tt_, gen_, mv2,
                                      main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get())
                                : detail::solve_endgame_root_window_abort<false>(
                                      P, O, -1, 0, parity, empties, tt_, gen_, mv2,
                                      main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get());
                            if (std::abs(sc2) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                                stop_flag_.store(true, std::memory_order_relaxed);
                            } else if (sc2 >= 0) {
                                if (mv2 >= 0 && mv2 < 64 && ((root_moves >> mv2) & 1ULL)) best_res.best_move = mv2;
                                best_res.score = 0;
                                best_res.completed_depth = empties;
                                best_res.exact_endgame = false;
                                wld_resolved = true;
                            } else {
                                best_res.score = std::min(best_res.score, std::clamp(sc2 * SCORE_UNIT, -SCORE_MAX, -SCORE_UNIT));
                                best_res.exact_endgame = false;
                            }
                        }
                    } else {
                        int mv1 = best_res.best_move;
                        int sc1 = (cfg.num_threads <= 1)
                            ? detail::solve_endgame_root_window_abort<true>(
                                  P, O, -1, 0, parity, empties, tt_, gen_, mv1,
                                  main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get())
                            : detail::solve_endgame_root_window_abort<false>(
                                  P, O, -1, 0, parity, empties, tt_, gen_, mv1,
                                  main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get());
                        if (std::abs(sc1) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                            stop_flag_.store(true, std::memory_order_relaxed);
                        } else if (sc1 <= -1) {
                            best_res.score = std::min(best_res.score, std::clamp(sc1 * SCORE_UNIT, -SCORE_MAX, -SCORE_UNIT));
                            best_res.exact_endgame = false;
                        } else {
                            if (mv1 >= 0 && mv1 < 64 && ((root_moves >> mv1) & 1ULL)) best_res.best_move = mv1;
                            int mv2 = best_res.best_move;
                            int sc2 = (cfg.num_threads <= 1)
                                ? detail::solve_endgame_root_window_abort<true>(
                                      P, O, 0, 1, parity, empties, tt_, gen_, mv2,
                                      main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get())
                                : detail::solve_endgame_root_window_abort<false>(
                                      P, O, 0, 1, parity, empties, tt_, gen_, mv2,
                                      main_ts.nodes, main_ts.abort, 0, main_ts.local_tt, mo_eval_.get());
                            if (std::abs(sc2) >= SCORE_ABORT || stop_flag_.load(std::memory_order_relaxed)) {
                                stop_flag_.store(true, std::memory_order_relaxed);
                            } else if (sc2 >= 1) {
                                if (mv2 >= 0 && mv2 < 64 && ((root_moves >> mv2) & 1ULL)) best_res.best_move = mv2;
                                best_res.score = std::clamp(sc2 * SCORE_UNIT, SCORE_UNIT, SCORE_MAX);
                                best_res.completed_depth = empties;
                                best_res.exact_endgame = false;
                                wld_resolved = true;
                            } else {
                                best_res.score = 0;
                                best_res.completed_depth = empties;
                                best_res.exact_endgame = false;
                                wld_resolved = true;
                            }
                        }
                    }
                }
            }

            if (!wld_resolved && sel_eg && !stop_flag_.load(std::memory_order_relaxed)) {
                if (has_deadline && std::chrono::steady_clock::now() >= deadline) {
                    stop_flag_.store(true, std::memory_order_relaxed);
                } else if (cfg.multi_stage_mpc) {
                    const uint8_t target_lvl = (empties >= 28) ? 4 : ((empties >= 26) ? 3 : 2);
                    if (target_lvl < 4) {
                        if (run_sel_eg_nws(P, O, empties, ply, 4, cfg, main_eval, main_ts,
                                                  best_res.best_move, best_res.score, best_res.completed_depth, true)) {
                            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - start_tp).count();
                            if (!has_soft || elapsed_ms < cur_soft_ms) {
                                (void)run_sel_eg_nws(P, O, empties, ply, target_lvl, cfg, main_eval, main_ts,
                                                            best_res.best_move, best_res.score, best_res.completed_depth, true);
                            }
                        }
                    } else {
                        (void)run_sel_eg_nws(P, O, empties, ply, target_lvl, cfg, main_eval, main_ts,
                                                    best_res.best_move, best_res.score, best_res.completed_depth, true);
                    }
                    if (!stop_flag_.load(std::memory_order_relaxed)) {
                        best_res.exact_endgame = false;
                    }
                } else {
                    const uint8_t eg_mpc_lvl = (cfg.mpc_enabled && mpc_ != nullptr && cfg.mpc_level > 0u)
                        ? MpcTable::midgame_mpc_level_for_t(cfg.endgame_mpc_t) : 0u;
                    (void)run_sel_eg_nws(P, O, empties, ply, eg_mpc_lvl, cfg, main_eval, main_ts,
                                                best_res.best_move, best_res.score, best_res.completed_depth, true);
                    if (!stop_flag_.load(std::memory_order_relaxed)) {
                        best_res.exact_endgame = false;
                    }
                }
            }
        }

        stop_flag_.store(true, std::memory_order_relaxed);
        uint64_t total_nodes = main_ts.nodes;
        if (num_workers > 0) {
            std::unique_lock<std::mutex> lk(pool_mtx_);
            done_cv_.wait(lk, [&]() { return active_workers_ == 0; });
            for (uint64_t wn : worker_nodes_) {
                total_nodes += wn;
            }
        }
        best_res.nodes = total_nodes;
        return best_res;
    }

