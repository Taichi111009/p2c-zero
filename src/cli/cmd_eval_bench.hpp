    cfg.base_endgame_wld_empties = ap.get_int("--base-endgame-wld", scli.endgame_wld_empties);
    cfg.cand_multi_stage_mpc     = scli.multi_stage_mpc || ap.has_flag("--cand-multi-mpc");
    cfg.base_multi_stage_mpc     = scli.multi_stage_mpc || ap.has_flag("--base-multi-mpc");
    cfg.cand_static_mpc          = scli.static_mpc || ap.has_flag("--cand-static-mpc");
    cfg.base_static_mpc          = scli.static_mpc || ap.has_flag("--base-static-mpc");
    cfg.cand_fast_gate           = scli.fast_gate || ap.has_flag("--cand-fast-gate");
    cfg.base_fast_gate           = scli.fast_gate || ap.has_flag("--base-fast-gate");
    cfg.fast_gate_mult           = scli.fast_gate_mult;
    cfg.cand_fast_gate_mult      = static_cast<float>(ap.get_double("--cand-fast-gate-mult", -1.0));
    cfg.base_fast_gate_mult      = static_cast<float>(ap.get_double("--base-fast-gate-mult", -1.0));
    cfg.cand_fast_move_order     = scli.fast_move_order || ap.has_flag("--cand-fast-mo");
    cfg.base_fast_move_order     = scli.fast_move_order || ap.has_flag("--base-fast-mo");
    const bool cand_en_lmr       = scli.raw_enable_lmr || ap.has_flag("--cand-mid-lmr") || ap.has_flag("--cand-enable-lmr");
    const bool base_en_lmr       = scli.raw_enable_lmr || ap.has_flag("--base-mid-lmr") || ap.has_flag("--base-enable-lmr");
    cfg.cand_midgame_lmr_v2      = scli.midgame_lmr_v2 || ap.has_flag("--cand-mid-lmr");
    cfg.base_midgame_lmr_v2      = scli.midgame_lmr_v2 || ap.has_flag("--base-mid-lmr");
    cfg.cand_endgame_ladder      = scli.endgame_ladder || ap.has_flag("--cand-eg-ladder");
    cfg.base_endgame_ladder      = scli.endgame_ladder || ap.has_flag("--base-eg-ladder");
    cfg.cand_eg_wld_first        = scli.eg_wld_first || ap.has_flag("--cand-eg-wld-first");
    cfg.base_eg_wld_first        = scli.eg_wld_first || ap.has_flag("--base-eg-wld-first");
    cfg.cand_cut_asym_mpc        = scli.cut_asym_mpc || ap.has_flag("--cand-cut-asym-mpc");
    cfg.base_cut_asym_mpc        = scli.cut_asym_mpc || ap.has_flag("--base-cut-asym-mpc");
    cfg.cut_mpc_t_delta          = scli.cut_mpc_t_delta;
    cfg.cand_mid_iir             = scli.mid_iir || ap.has_flag("--cand-mid-iir");
    cfg.base_mid_iir             = scli.mid_iir || ap.has_flag("--base-mid-iir");
    cfg.iir_min_depth            = scli.iir_min_depth;
    cfg.cand_mid_multicut        = scli.mid_multicut || ap.has_flag("--cand-mid-multicut");
    cfg.base_mid_multicut        = scli.mid_multicut || ap.has_flag("--base-mid-multicut");
    cfg.multicut_m               = scli.multicut_m;
    cfg.multicut_c               = scli.multicut_c;
    cfg.cand_disable_lmr         = (scli.raw_no_lmr || ap.has_flag("--cand-no-lmr")) ? true : !cand_en_lmr;
    cfg.base_disable_lmr         = (scli.raw_no_lmr || ap.has_flag("--base-no-lmr")) ? true : !base_en_lmr;
    cfg.cand_mpc_no_recursive    = scli.mpc_no_recursive || ap.has_flag("--cand-mpc-no-rec");
    cfg.base_mpc_no_recursive    = scli.mpc_no_recursive || ap.has_flag("--base-mpc-no-rec");
    cfg.cand_mid_mpc_recursive   = scli.mid_mpc_recursive || ap.has_flag("--cand-mid-mpc-rec");
    cfg.base_mid_mpc_recursive   = scli.mid_mpc_recursive || ap.has_flag("--base-mid-mpc-rec");
    cfg.d1_skip_moves_empties    = scli.d1_skip_moves_empties;
    cfg.d2_tt_probe              = scli.d2_tt_probe;
    cfg.static_mpc_d2_t_offset   = scli.static_mpc_d2_t_offset;
    cfg.mid_mpc_d3               = scli.mid_mpc_d3;
    cfg.mo_1ply_top_k            = scli.mo_1ply_top_k;
    cfg.etc_min_depth            = scli.etc_min_depth;
    cfg.cand_use_corr_hist       = scli.use_corr_hist || ap.has_flag("--cand-corr-hist");
    cfg.base_use_corr_hist       = scli.use_corr_hist || ap.has_flag("--base-corr-hist");
    cfg.corr_hist_scale          = scli.corr_hist_scale;
    cfg.cand_mpc_tt_store        = scli.mpc_tt_store || ap.has_flag("--cand-mpc-tt-store");
    cfg.base_mpc_tt_store        = scli.mpc_tt_store || ap.has_flag("--base-mpc-tt-store");
    cfg.cand_use_ua_mpc          = scli.use_ua_mpc || ap.has_flag("--cand-ua-mpc");
    cfg.base_use_ua_mpc          = scli.use_ua_mpc || ap.has_flag("--base-ua-mpc");
    cfg.ua_mpc_strength          = scli.ua_mpc_strength;
    cfg.cand_mo_eval             = cand_mo;
    cfg.base_mo_eval             = base_mo;
    cfg.cand_mid_mo_eval         = cand_mid_mo;
    cfg.base_mid_mo_eval         = base_mid_mo;
    cfg.num_threads              = std::max(1, ap.get_int("--threads", 4));
    cfg.tt_mb               = static_cast<size_t>(std::max(1, ap.get_int("--tt-mb", 32)));
    cfg.smp                 = ap.has_flag("--smp");
    cfg.mpc_enabled         = (cand_mpc_ptr != nullptr || base_mpc_ptr != nullptr);
    cfg.mpc_t_base          = scli.mpc_t_base;
    const std::string shared_params_p = ap.get_str("--params-file", "");
    cfg.cand_params_file    = ap.get_str("--cand-params-file", shared_params_p);
    cfg.base_params_file    = ap.get_str("--base-params-file", shared_params_p);
    if (!cfg.cand_params_file.empty()) {
        p2c::search::SearchConfig probe{};
        if (!p2c::search::load_search_params_file(cfg.cand_params_file, probe)) {
            std::fprintf(stderr, "Error: failed to load --cand-params-file '%s'\n", cfg.cand_params_file.c_str());
            return 1;
        }
    }
    if (!cfg.base_params_file.empty()) {
        p2c::search::SearchConfig probe{};
        if (!p2c::search::load_search_params_file(cfg.base_params_file, probe)) {
            std::fprintf(stderr, "Error: failed to load --base-params-file '%s'\n", cfg.base_params_file.c_str());
            return 1;
        }
    }
    cfg.sprt.elo0           = ap.get_double("--elo0", 0.0);
    cfg.sprt.elo1           = ap.get_double("--elo1", 15.0);
    cfg.sprt.max_games      = ap.get_int("--max-games", 600);

    bool ok2 = false;
    bool ok = dispatch_eval(mk_cand, cand_w, [&](const auto& c_ev) {
        ok2 = dispatch_eval(mk_base, base_w, [&](const auto& b_ev) {
            const auto res = p2c::arena::run_xot_arena(c_ev, cand_mpc_ptr, b_ev, base_mpc_ptr, openings, cfg);
            std::printf("%s (%.2fs, %llu nodes)\n",
                        res.sprt.format_summary().c_str(), res.elapsed_sec,
                        static_cast<unsigned long long>(res.total_nodes));
            const double c_avgd = (res.cand_stats.moves > 0)
                ? (static_cast<double>(res.cand_stats.depth_sum) / static_cast<double>(res.cand_stats.moves))
                : 0.0;
            const double b_avgd = (res.base_stats.moves > 0)
                ? (static_cast<double>(res.base_stats.depth_sum) / static_cast<double>(res.base_stats.moves))
                : 0.0;
            const double c_knps = (res.cand_stats.sec > 1e-6)
                ? (static_cast<double>(res.cand_stats.nodes) / (res.cand_stats.sec * 1000.0))
                : 0.0;
            const double b_knps = (res.base_stats.sec > 1e-6)
                ? (static_cast<double>(res.base_stats.nodes) / (res.base_stats.sec * 1000.0))
                : 0.0;
            std::printf("SideStats[Cand: nodes=%llu (%.1fkNPS, avg_d=%.2f, %.2fs) vs Base: nodes=%llu (%.1fkNPS, avg_d=%.2f, %.2fs)]\n",
                        static_cast<unsigned long long>(res.cand_stats.nodes), c_knps, c_avgd, res.cand_stats.sec,
                        static_cast<unsigned long long>(res.base_stats.nodes), b_knps, b_avgd, res.base_stats.sec);
        }, base_pwl_p, base_fg_p);
    }, cand_pwl_p, cand_fg_p);
    return (ok && ok2) ? 0 : 1;
}

inline int cmd_bench_edax(const ArgParser& ap) {
    ModelKind mk = ModelKind::P2CoreV3;
    if (!parse_model_kind(ap.get_str("--model", "cand_b8"), mk)) return 1;
    const std::string weights = ap.get_str("--weights", "");
    const std::string xot_p   = ap.get_str("--xot", "data/xot_openings.txt");
    const std::string mpc_p   = ap.get_str("--mpc-csv", "");
    const std::string pwl_p   = ap.get_str("--pwl-csv", "");
    const std::string fg_p    = ap.get_str("--fg-csv", "");
    const std::string mo_p     = ap.get_str("--eg-mo", "");
    const std::string mid_mo_p = ap.get_str("--mid-mo", "");

    bool mo_ok = true, mid_mo_ok = true;
    auto mo_eval     = load_eg_mo_file(mo_p, mo_ok);
    auto mid_mo_eval = load_mid_mo_file(mid_mo_p, mid_mo_ok);
    if (!mo_ok || !mid_mo_ok) return 1;

    auto openings = p2c::arena::load_xot_openings(xot_p);
    if (openings.empty()) openings = p2c::arena::generate_xot_openings(300);

    p2c::search::MpcTable mpc;
    const p2c::search::MpcTable* mpc_ptr = nullptr;
    const double eg_mpc_c0 = ap.get_double("--eg-mpc-c0", 0.0);
    if (!mpc_p.empty()) {
        if (!p2c::train::load_calibrated_mpc(mpc_p, mpc)) {
            std::fprintf(stderr, "Error: failed to load --mpc-csv '%s'\n", mpc_p.c_str());
            return 1;
        }
        if (eg_mpc_c0 > 0.0) {
            mpc.override_param_eg_c0(static_cast<float>(eg_mpc_c0), 1.0f);
        }
        mpc_ptr = &mpc;
    }

    p2c::arena::EdaxBenchConfig cfg{};
    cfg.edax_bin            = ap.get_str("--edax-bin", "/home/ubuntu/edax-reversi/bin/lEdax-armv8.2-a");
    cfg.eval_file           = ap.get_str("--edax-eval", "");
    cfg.edax_level          = ap.get_int("--edax-level", 1);
    cfg.num_pairs           = ap.get_int("--pairs", 100);
    cfg.engine_depth        = ap.get_int("--depth", 4);
    cfg.engine_time_ms      = ap.get_int("--time-ms", 0);
    cfg.engine_game_time_ms = ap.get_int("--game-time-ms", 0);
    cfg.edax_move_time_ms   = ap.get_int("--edax-move-time-ms", 0);
    cfg.edax_game_time_ms   = ap.get_int("--edax-game-time-ms", 0);
    const int equal_game_ms = ap.get_int("--equal-game-time-ms", 0);
    const int equal_move_ms = ap.get_int("--equal-move-time-ms", 0);
    if (equal_game_ms > 0) {
        cfg.engine_game_time_ms = equal_game_ms;
        cfg.edax_game_time_ms   = equal_game_ms;
        cfg.edax_level          = 60;
        cfg.engine_depth        = 60;
        cfg.engine_time_ms      = 0;
        cfg.edax_move_time_ms   = 0;
    } else if (equal_move_ms > 0) {
        cfg.engine_time_ms      = equal_move_ms;
        cfg.edax_move_time_ms   = equal_move_ms;
        cfg.edax_level          = 60;
        cfg.engine_depth        = 60;
        cfg.engine_game_time_ms = 0;
        cfg.edax_game_time_ms   = 0;
    }
    const auto scli = parse_common_search_cli(ap, false);
    cfg.endgame_empties        = scli.endgame_empties;
    cfg.endgame_wld_empties    = scli.endgame_wld_empties;
    cfg.endgame_mpc_empties    = scli.endgame_mpc_empties;
    cfg.endgame_mpc_t          = scli.endgame_mpc_t;
    cfg.endgame_mpc_leaf_exact = scli.endgame_mpc_leaf_exact;
    cfg.num_threads            = std::max(1, ap.get_int("--threads", 4));
    cfg.tt_mb               = static_cast<size_t>(std::max(1, ap.get_int("--tt-mb", 32)));
    cfg.mpc_enabled         = (mpc_ptr != nullptr);
    cfg.mpc_t_base          = scli.mpc_t_base;
    cfg.multi_stage_mpc     = scli.multi_stage_mpc;
    cfg.static_mpc          = scli.static_mpc;
    cfg.fast_gate           = scli.fast_gate;
    cfg.fast_gate_mult      = scli.fast_gate_mult;
    cfg.fast_move_order     = scli.fast_move_order;
    cfg.midgame_lmr_v2      = scli.midgame_lmr_v2;
    cfg.endgame_ladder      = scli.endgame_ladder;
    cfg.eg_wld_first        = scli.eg_wld_first;
    cfg.cut_asym_mpc        = scli.cut_asym_mpc;
    cfg.cut_mpc_t_delta     = scli.cut_mpc_t_delta;
    cfg.mid_iir             = scli.mid_iir;
    cfg.iir_min_depth       = scli.iir_min_depth;
    cfg.mid_multicut        = scli.mid_multicut;
    cfg.multicut_m          = scli.multicut_m;
    cfg.multicut_c          = scli.multicut_c;
    cfg.disable_lmr         = scli.disable_lmr;
    cfg.mpc_no_recursive       = scli.mpc_no_recursive;
    cfg.mid_mpc_recursive      = scli.mid_mpc_recursive;
    cfg.d1_skip_moves_empties  = scli.d1_skip_moves_empties;
    cfg.d2_tt_probe            = scli.d2_tt_probe;
    cfg.static_mpc_d2_t_offset = scli.static_mpc_d2_t_offset;
    cfg.mid_mpc_d3             = scli.mid_mpc_d3;
    cfg.mo_1ply_top_k          = scli.mo_1ply_top_k;
    cfg.etc_min_depth          = scli.etc_min_depth;
    cfg.use_corr_hist          = scli.use_corr_hist;
    cfg.corr_hist_scale        = scli.corr_hist_scale;
    cfg.use_ua_mpc             = scli.use_ua_mpc;
    cfg.ua_mpc_strength        = scli.ua_mpc_strength;
    cfg.use_ua_mpc             = scli.use_ua_mpc;
    cfg.ua_mpc_strength        = scli.ua_mpc_strength;
    cfg.edax_restart_per_game  = ap.has_flag("--edax-restart-per-game");
    cfg.forfeit_on_time        = ap.has_flag("--forfeit-on-time");
    cfg.mo_eval                = mo_eval;
    cfg.mid_mo_eval            = mid_mo_eval;
    cfg.params_file         = ap.get_str("--params-file", "");
    if (!cfg.params_file.empty()) {
        p2c::search::SearchConfig probe{};
        if (!p2c::search::load_search_params_file(cfg.params_file, probe)) {
            std::fprintf(stderr, "Error: failed to load --params-file '%s'\n", cfg.params_file.c_str());
            return 1;
        }
    }
    cfg.log_csv             = ap.get_str("--log", "");
    cfg.trace_csv           = ap.get_str("--trace-csv", "");
    cfg.gen_id              = static_cast<uint32_t>(ap.get_int("--gen", 0));
    cfg.model_name          = model_kind_name(mk);

    if (!p2c::arena::EdaxProcess::is_available(cfg.edax_bin)) {
        std::fprintf(stderr, "Error: Edax binary not executable at '%s'\n", cfg.edax_bin.c_str());
        return 1;
    }
    if (cfg.edax_game_time_ms > 0 && cfg.edax_game_time_ms < 2500) {
        std::fprintf(stderr,
            "Warning: Edax 4.7 enforces minimal_needed_time=100ms/move (~1.5s/game floor); "
            "equal-game-time-ms=%d will give Edax extra time. Use >=3000ms for strict 1:1 clock parity.\n",
            cfg.edax_game_time_ms);
    }
    if (cfg.edax_move_time_ms > 0 && cfg.edax_move_time_ms < 1000) {
        std::fprintf(stderr,
            "Warning: Edax 4.7 clamps per-move time (-t) to a minimum of 1000ms (1s); "
            "edax-move-time-ms=%d will be clamped to 1000ms.\n",
            cfg.edax_move_time_ms);
    }

    bool bench_ok = false;
    bool ok = dispatch_eval(mk, weights, [&](const auto& ev) {
        const auto res = p2c::arena::run_edax_benchmark(ev, mpc_ptr, openings, cfg);
        bench_ok = res.available;
        std::printf("EdaxBench[-l %d, book=off]: Games=%d W=%d D=%d L=%d | WR=%.2f%% AvgDiff=%+.2f Elo=%.1f +/-%.1f (%.2fs)\n",
                    cfg.edax_level, res.games, res.wins, res.draws, res.losses,
                    res.win_rate * 100.0, res.avg_disc_diff, res.elo, res.elo_ci95, res.elapsed_sec);
        const double p2c_spg  = (res.games > 0) ? (res.p2c_total_sec / static_cast<double>(res.games)) : 0.0;
        const double edax_spg = (res.games > 0) ? (res.edax_total_sec / static_cast<double>(res.games)) : 0.0;
        const double p2c_mpm  = (res.p2c_moves > 0) ? (res.p2c_total_sec * 1000.0 / static_cast<double>(res.p2c_moves)) : 0.0;
        const double edax_mpm = (res.edax_moves > 0) ? (res.edax_total_sec * 1000.0 / static_cast<double>(res.edax_moves)) : 0.0;
        std::printf("Time[P2C=%.2fs/g (%.0fms/m, avg_d=%.1f) vs Edax=%.2fs/g (%.0fms/m)]\n",
                    p2c_spg, p2c_mpm, res.p2c_avg_depth, edax_spg, edax_mpm);
        const int g1_n = res.g1_wins + res.g1_draws + res.g1_losses;
        const int g2_n = res.g2_wins + res.g2_draws + res.g2_losses;
        const double g1_wr = (g1_n > 0) ? (100.0 * (res.g1_wins + 0.5 * res.g1_draws) / g1_n) : 0.0;
        const double g2_wr = (g2_n > 0) ? (100.0 * (res.g2_wins + 0.5 * res.g2_draws) / g2_n) : 0.0;
        const double ex_pct = (res.games > 0) ? (100.0 * res.exact_games / res.games) : 0.0;
        std::printf("Audit[Game1(B): %d-%d-%d (%.2f%%) | Game2(W): %d-%d-%d (%.2f%%) | ExactReach=%.1f%% (avg_emp=%.1f) | restart=%d]\n",
                    res.g1_wins, res.g1_draws, res.g1_losses, g1_wr,
                    res.g2_wins, res.g2_draws, res.g2_losses, g2_wr,
                    ex_pct, res.exact_avg_empties, cfg.edax_restart_per_game ? 1 : 0);
        if (res.protocol_errors > 0) {
            std::fprintf(stderr, "Warning: EdaxBench protocol_errors=%d\n", res.protocol_errors);
        }
    }, pwl_p, fg_p);
    return (ok && bench_ok) ? 0 : 1;
}

inline int cmd_bench_ffo(const ArgParser& ap) {
    ModelKind mk = ModelKind::P2CoreV3;
    if (!parse_model_kind(ap.get_str("--model", "cand_a_auto"), mk)) return 1;
    const std::string weights = ap.get_str("--weights", "");
    const std::string ffo_p   = ap.get_str("--ffo", "data/ffo40_59.pos");
    const std::string mpc_p   = ap.get_str("--mpc-csv", "");
    const std::string pwl_p   = ap.get_str("--pwl-csv", "");
    const std::string fg_p    = ap.get_str("--fg-csv", "");
    const std::string mo_p     = ap.get_str("--eg-mo", "");
    const std::string mid_mo_p = ap.get_str("--mid-mo", "");
    const std::string params_p = ap.get_str("--params-file", "");
    const std::string jitter_ring_p = ap.get_str("--jitter-ring", "");
    const int jitter_samples        = std::max(1, ap.get_int("--jitter-samples", 2048));
    if (!params_p.empty()) {
        p2c::search::SearchConfig probe{};
        if (!p2c::search::load_search_params_file(params_p, probe)) {
            std::fprintf(stderr, "Error: failed to load --params-file '%s'\n", params_p.c_str());
            return 1;
        }
    }
    const auto scli = parse_common_search_cli(ap, false, 0);
    const int limit             = std::max(1, ap.get_int("--limit", 20));
    const int eval_depth        = ap.get_int("--eval-depth", 10);
    const int threads           = std::max(1, ap.get_int("--threads", 4));
    const size_t tt_mb          = static_cast<size_t>(std::max(1, ap.get_int("--tt-mb", 256)));
    const bool run_exact        = ap.has_flag("--exact");
    const bool use_local_tt     = !ap.has_flag("--no-local-tt");

    bool mo_ok = true, mid_mo_ok = true;
    auto mo_eval     = load_eg_mo_file(mo_p, mo_ok);
    auto mid_mo_eval = load_mid_mo_file(mid_mo_p, mid_mo_ok);
    if (!mo_ok || !mid_mo_ok) return 1;

    struct FfoItem {
        int id;
        std::string board64;
        char side;
        int expected_score;
        std::string expected_move;
    };
    std::vector<FfoItem> items;
    {
        std::ifstream ifs(ffo_p);
        if (!ifs) {
            std::fprintf(stderr, "Error: failed to open FFO file '%s'\n", ffo_p.c_str());
            return 1;
        }
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            FfoItem it{};
            if (iss >> it.id >> it.board64 >> it.side >> it.expected_score >> it.expected_move) {
                items.push_back(std::move(it));
            }
        }
    }
    if (items.empty()) return 1;
    const size_t count = std::min<size_t>(static_cast<size_t>(limit), items.size());

    p2c::search::MpcTable mpc;
    const p2c::search::MpcTable* mpc_ptr = nullptr;
    const double eg_mpc_c0 = ap.get_double("--eg-mpc-c0", 0.0);
    if (!mpc_p.empty()) {
        if (!p2c::train::load_calibrated_mpc(mpc_p, mpc)) {
            std::fprintf(stderr, "Error: failed to load --mpc-csv '%s'\n", mpc_p.c_str());
            return 1;
        }
        if (eg_mpc_c0 > 0.0) {
            mpc.override_param_eg_c0(static_cast<float>(eg_mpc_c0), 1.0f);
        }
        mpc_ptr = &mpc;
    }

    int match_top1 = 0;
    int exact_pass = 0;
    double mae_sum = 0.0;
    uint64_t eval_nodes = 0, exact_nodes = 0;
    double eval_ms = 0.0, exact_ms = 0.0;

    std::vector<p2c::train::detail::EvalJitterPos> jitter_pos;
    if (!jitter_ring_p.empty()) {
        p2c::train::MmapRingBufferV2 jring;
        if (!jring.open(jitter_ring_p, 0ULL, false, true) || jring.size() == 0) {
            std::fprintf(stderr, "Error: failed to open --jitter-ring '%s'\n", jitter_ring_p.c_str());
            return 1;
        }
        const uint64_t jn = jring.size();
        const size_t buckets = std::min<size_t>(static_cast<size_t>(jn), static_cast<size_t>(jitter_samples));
        jitter_pos.reserve(buckets);
        for (size_t b = 0; b < buckets; ++b) {
            const uint64_t i0 = (static_cast<uint64_t>(b) * jn) / static_cast<uint64_t>(buckets);
            const uint64_t i1 = (static_cast<uint64_t>(b + 1u) * jn) / static_cast<uint64_t>(buckets);
            for (uint64_t i = i0; i < i1; ++i) {
                const p2c::train::Sample32& s = jring.at_logical(i);
                if ((s.flags & p2c::S32_OFFPOLICY_TRUNC) != 0u) continue;
                const int ply = static_cast<int>(s.ply);
                if (ply < 12 || ply > 41) continue;
                if (p2c::bb::get_moves(s.P, s.O) == 0ULL) continue;
                jitter_pos.push_back(p2c::train::detail::EvalJitterPos{s.P, s.O, ply});
                break;
            }
        }
        jring.close();
    }
    p2c::train::detail::EvalJitterStats jitter_stats{};

    bool ok = dispatch_eval(mk, weights, [&](const auto& ev) {
        using EvalT = std::decay_t<decltype(ev)>;
        p2c::search::TranspositionTable tt(tt_mb);
        p2c::search::SearchEngine<EvalT> engine(tt, mpc_ptr, ev);
        engine.set_endgame_mo(mo_eval);
        engine.set_midgame_mo(mid_mo_eval);

        std::printf("=== Trained-Eval FFO Benchmark (%zu problems, eval_d=%d, mpc=%s, T=%d, exact=%d, eg_mo=%s, local_tt=%d) ===\n",
                    count, eval_depth, mpc_ptr ? "ON" : "OFF", threads, run_exact ? 1 : 0,
                    mo_eval ? "ON" : "OFF", use_local_tt ? 1 : 0);
        std::printf("  ID   Emp   Ply  Eval(d)   Exp   Move/Exp   Exact   ExactNodes\n");

        for (size_t i = 0; i < count; ++i) {
            const auto& it = items[i];
            const p2c::Board b = p2c::board_from_string(it.board64, it.side);
            const int emp = b.empties();
            const int ply = 60 - emp;

            tt.clear();
            engine.clear_aux_tt();
            p2c::search::SearchConfig sc{};
            sc.max_depth              = eval_depth;
            sc.endgame_exact_empties  = scli.endgame_empties;
            sc.endgame_wld_empties    = scli.endgame_wld_empties;
            sc.endgame_mpc_empties    = scli.endgame_mpc_empties;
            sc.endgame_mpc_t          = scli.endgame_mpc_t;
            sc.endgame_mpc_leaf_exact = scli.endgame_mpc_leaf_exact;
            sc.num_threads            = threads;
            sc.mpc_enabled            = (mpc_ptr != nullptr);
            sc.mpc_t_base             = scli.mpc_t_base;
            sc.multi_stage_mpc        = scli.multi_stage_mpc;
            sc.static_mpc             = scli.static_mpc;
            sc.fast_gate              = scli.fast_gate;
            sc.fast_gate_mult         = scli.fast_gate_mult;
            sc.fast_move_order        = scli.fast_move_order;
            sc.midgame_lmr_v2         = scli.midgame_lmr_v2;
            sc.endgame_ladder         = scli.endgame_ladder;
            sc.eg_wld_first           = scli.eg_wld_first;
            sc.cut_asym_mpc           = scli.cut_asym_mpc;
            sc.cut_mpc_t_delta        = scli.cut_mpc_t_delta;
            sc.mid_iir                = scli.mid_iir;
            sc.iir_min_depth          = scli.iir_min_depth;
            sc.mid_multicut           = scli.mid_multicut;
            sc.multicut_m             = scli.multicut_m;
            sc.multicut_c             = scli.multicut_c;
            sc.disable_lmr            = scli.disable_lmr;
            sc.mpc_no_recursive       = scli.mpc_no_recursive;
            sc.mid_mpc_recursive      = scli.mid_mpc_recursive;
            sc.d1_skip_moves_empties  = scli.d1_skip_moves_empties;
            sc.d2_tt_probe            = scli.d2_tt_probe;
            sc.static_mpc_d2_t_offset = scli.static_mpc_d2_t_offset;
            sc.mid_mpc_d3             = scli.mid_mpc_d3;
            sc.mo_1ply_top_k          = scli.mo_1ply_top_k;
            sc.etc_min_depth          = scli.etc_min_depth;
            sc.use_local_tt           = use_local_tt;
            sc.use_corr_hist          = scli.use_corr_hist;
            sc.corr_hist_scale        = scli.corr_hist_scale;
            sc.mpc_tt_store           = scli.mpc_tt_store;
            sc.use_ua_mpc             = scli.use_ua_mpc;
            sc.ua_mpc_strength        = scli.ua_mpc_strength;
            if (!params_p.empty()) {
                (void)p2c::search::load_search_params_file(params_p, sc);
            }
            const auto t0 = std::chrono::steady_clock::now();
            const auto er = engine.search(b.P, b.O, ply, sc);
            const auto t1 = std::chrono::steady_clock::now();
            eval_ms    += std::chrono::duration<double, std::milli>(t1 - t0).count();
            eval_nodes += er.nodes;

            const double est_discs = static_cast<double>(er.score) / static_cast<double>(p2c::SCORE_UNIT);
            mae_sum += std::abs(est_discs - static_cast<double>(it.expected_score));
            const std::string mv_str = p2c::move_to_string(er.best_move);
            std::string exp_lower = it.expected_move;
            for (char& c : exp_lower) {
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            }
            if (mv_str == exp_lower) ++match_top1;

            int ex_sc = 0;
            uint64_t ex_n = 0;
            if (run_exact) {
                tt.clear();
                int ex_mv = p2c::MOVE_NONE;
                const auto e0 = std::chrono::steady_clock::now();
                ex_sc = p2c::search::solve_endgame_nws_smp(
                    b.P, b.O, tt, 1, threads, ex_mv, ex_n, 0, mo_eval.get(), use_local_tt
                );
                const auto e1 = std::chrono::steady_clock::now();
                exact_ms    += std::chrono::duration<double, std::milli>(e1 - e0).count();
                exact_nodes += ex_n;
                if (ex_sc == it.expected_score) ++exact_pass;
            }
            if (run_exact) {
                std::printf("  #%-2d   %2d   %2d   %+6.2f  %+4d   %-4s/%-4s  %+4d  %11llu\n",
                            it.id, emp, ply, est_discs, it.expected_score,
                            mv_str.c_str(), it.expected_move.c_str(),
                            ex_sc, static_cast<unsigned long long>(ex_n));
            } else {
                std::printf("  #%-2d   %2d   %2d   %+6.2f  %+4d   %-4s/%-4s   --         --\n",
                            it.id, emp, ply, est_discs, it.expected_score,
                            mv_str.c_str(), it.expected_move.c_str());
            }
            std::fflush(stdout);
        }
        if (!jitter_ring_p.empty()) {
            jitter_stats = p2c::train::detail::compute_eval_jitter_1ply(ev, jitter_pos);
        }
    }, pwl_p, fg_p);
    if (!ok) return 1;
    std::printf("--------------------------------------------------------------------\n");
    std::printf("Eval Summary: MAE=%.2f discs | Top1_Move=%d/%zu | EvalNodes=%llu (%.2fs)\n",
                mae_sum / static_cast<double>(count), match_top1, count,
                static_cast<unsigned long long>(eval_nodes), eval_ms / 1000.0);
    if (run_exact) {
        const double mnps = (exact_ms > 0.0) ? (static_cast<double>(exact_nodes) / (exact_ms * 1000.0)) : 0.0;
        std::printf("Exact Summary: PASS=%d/%zu | ExactNodes=%llu (%.2fs, %.2f MNPS)\n",
                    exact_pass, count, static_cast<unsigned long long>(exact_nodes),
                    exact_ms / 1000.0, mnps);
    }
    if (!jitter_ring_p.empty()) {
        const std::string jlabel = weights.empty() ? ap.get_str("--model", "cand_a_auto") : weights;
        std::printf("EvalJitter[%s]: n=%llu all=%.4f eg19_26=%.4f (n_eg=%llu) discs\n",
                    jlabel.c_str(),
                    static_cast<unsigned long long>(jitter_stats.count_all),
                    jitter_stats.mean_all,
                    jitter_stats.mean_eg19_26,
                    static_cast<unsigned long long>(jitter_stats.count_eg));
    }
    if (run_exact && exact_pass != static_cast<int>(count)) return 2;
    return 0;
}

inline int cmd_spsa_tune(const ArgParser& ap) {
    ModelKind mk = ModelKind::P2CoreV3Lin;
    if (!parse_model_kind(ap.get_str("--model", "p2core_v3_lin"), mk)) return 1;

    const std::string weights  = ap.get_str("--weights", "");
    const std::string xot_p    = ap.get_str("--xot", "data/xot_openings.txt");
    const std::string mpc_p    = ap.get_str("--mpc-csv", "");
    const std::string pwl_p    = ap.get_str("--pwl-csv", "");
    const std::string fg_p     = ap.get_str("--fg-csv", "");
    const std::string mo_p     = ap.get_str("--eg-mo", "");
    const std::string mid_mo_p = ap.get_str("--mid-mo", "");
    const std::string group    = ap.get_str("--group", "group1");

    bool mo_ok = true, mid_mo_ok = true;
    auto mo_eval     = load_eg_mo_file(mo_p, mo_ok);
    auto mid_mo_eval = load_mid_mo_file(mid_mo_p, mid_mo_ok);
    if (!mo_ok || !mid_mo_ok) return 1;

    auto holdout_xot = p2c::arena::load_xot_openings(xot_p);
    if (holdout_xot.empty()) {
        holdout_xot = p2c::arena::generate_xot_openings(300);
    }

    p2c::search::MpcTable mpc;
    const p2c::search::MpcTable* mpc_ptr = nullptr;
    const double eg_mpc_c0 = ap.get_double("--eg-mpc-c0", 0.0);
    if (!mpc_p.empty()) {
        if (!p2c::train::load_calibrated_mpc(mpc_p, mpc)) {
            std::fprintf(stderr, "Error: failed to load MPC CSV '%s'\n", mpc_p.c_str());
            return 1;
        }
        if (eg_mpc_c0 > 0.0) {
            mpc.override_param_eg_c0(static_cast<float>(eg_mpc_c0), 1.0f);
        }
        mpc_ptr = &mpc;
    }

    const auto scli = parse_common_search_cli(ap, true);

    p2c::arena::SpsaConfig cfg{};
    cfg.iters                  = ap.get_int("--iters", 100);
    cfg.pairs_per_iter         = ap.get_int("--pairs-per-iter", ap.get_int("--pairs", 8));
    cfg.num_threads            = ap.get_int("--threads", 4);
    cfg.tt_mb                  = static_cast<size_t>(std::max(1, ap.get_int("--tt-mb", 16)));
    cfg.game_time_ms           = ap.get_int("--game-time-ms", 500);
    cfg.time_limit_ms          = ap.get_int("--time-ms", 0);
    cfg.depth                  = ap.get_int("--depth", 60);
    cfg.endgame_empties        = scli.endgame_empties;
    cfg.endgame_wld_empties    = scli.endgame_wld_empties;
    cfg.endgame_mpc_empties    = scli.endgame_mpc_empties;
    cfg.endgame_mpc_t          = scli.endgame_mpc_t;
    cfg.endgame_mpc_leaf_exact = scli.endgame_mpc_leaf_exact;
    cfg.mpc_enabled            = (mpc_ptr != nullptr);
    cfg.mpc_t_base             = scli.mpc_t_base;
    cfg.multi_stage_mpc        = scli.multi_stage_mpc;
    cfg.static_mpc             = scli.static_mpc;
    cfg.fast_gate              = scli.fast_gate;
    cfg.fast_gate_mult         = scli.fast_gate_mult;
    cfg.fast_move_order        = scli.fast_move_order;
    cfg.midgame_lmr_v2         = scli.midgame_lmr_v2;
    cfg.endgame_ladder         = scli.endgame_ladder;
    cfg.disable_lmr            = scli.disable_lmr;
    cfg.mpc_no_recursive       = scli.mpc_no_recursive;
    cfg.mid_mpc_recursive      = scli.mid_mpc_recursive;
    cfg.d1_skip_moves_empties  = scli.d1_skip_moves_empties;
    cfg.d2_tt_probe            = scli.d2_tt_probe;
    cfg.static_mpc_d2_t_offset = scli.static_mpc_d2_t_offset;
    cfg.mid_mpc_d3             = scli.mid_mpc_d3;
    cfg.mo_1ply_top_k          = scli.mo_1ply_top_k;
    cfg.etc_min_depth          = scli.etc_min_depth;
    cfg.use_corr_hist          = scli.use_corr_hist;
    cfg.corr_hist_scale        = scli.corr_hist_scale;
    cfg.use_ua_mpc             = scli.use_ua_mpc;
    cfg.ua_mpc_strength        = scli.ua_mpc_strength;
    cfg.mo_eval                = mo_eval;
    cfg.mid_mo_eval            = mid_mo_eval;
    cfg.w_wdl                  = ap.get_double("--w-wdl", 0.85);
    cfg.disc_tau               = ap.get_double("--disc-tau", 6.0);
    cfg.polyak_tail_frac       = ap.get_double("--polyak-tail", 0.25);
    cfg.monitor_every          = ap.get_int("--monitor-every", 500);
    cfg.monitor_pairs          = ap.get_int("--monitor-pairs", 200);
    cfg.abort_elo_drop         = ap.get_double("--abort-elo-drop", -10.0);
    cfg.abort_consec           = ap.get_int("--abort-consec", 2);
    cfg.seed                   = ap.get_u64("--seed", 0x5A5A2026ULL);
    cfg.init_params_file       = ap.get_str("--init-params-file", "");
    cfg.out_final_params       = ap.get_str("--out-final", "");
    cfg.out_polyak_params      = ap.get_str("--out-polyak", "");
    cfg.trace_csv              = ap.get_str("--trace-csv", "");

    if (!cfg.out_final_params.empty() && !safe_create_parent_dir(cfg.out_final_params)) return 1;
    if (!cfg.out_polyak_params.empty() && !safe_create_parent_dir(cfg.out_polyak_params)) return 1;
    if (!cfg.trace_csv.empty() && !safe_create_parent_dir(cfg.trace_csv)) return 1;

    p2c::search::SearchConfig init_scfg{};
    init_scfg.max_depth              = cfg.depth;
    init_scfg.time_limit_ms          = cfg.time_limit_ms;
    init_scfg.endgame_exact_empties  = cfg.endgame_empties;
    init_scfg.endgame_wld_empties    = cfg.endgame_wld_empties;
    init_scfg.endgame_mpc_empties    = cfg.endgame_mpc_empties;
    init_scfg.endgame_mpc_t          = cfg.endgame_mpc_t;
    init_scfg.endgame_mpc_leaf_exact = cfg.endgame_mpc_leaf_exact;
    init_scfg.mpc_enabled            = cfg.mpc_enabled;
    init_scfg.mpc_t_base             = cfg.mpc_t_base;
    init_scfg.multi_stage_mpc        = cfg.multi_stage_mpc;
    init_scfg.static_mpc             = cfg.static_mpc;
    init_scfg.fast_gate              = cfg.fast_gate;
    init_scfg.fast_gate_mult         = cfg.fast_gate_mult;
    init_scfg.fast_move_order        = cfg.fast_move_order;
    init_scfg.midgame_lmr_v2         = cfg.midgame_lmr_v2;
    init_scfg.endgame_ladder         = cfg.endgame_ladder;
    init_scfg.disable_lmr            = cfg.disable_lmr;
    init_scfg.mpc_no_recursive       = cfg.mpc_no_recursive;
    init_scfg.mid_mpc_recursive      = cfg.mid_mpc_recursive;
    init_scfg.d1_skip_moves_empties  = cfg.d1_skip_moves_empties;
    init_scfg.d2_tt_probe            = cfg.d2_tt_probe;
    init_scfg.static_mpc_d2_t_offset = cfg.static_mpc_d2_t_offset;
    init_scfg.mid_mpc_d3             = cfg.mid_mpc_d3;
    init_scfg.mo_1ply_top_k          = cfg.mo_1ply_top_k;
    init_scfg.etc_min_depth          = cfg.etc_min_depth;
    init_scfg.use_corr_hist          = cfg.use_corr_hist;
    init_scfg.corr_hist_scale        = cfg.corr_hist_scale;
    init_scfg.use_ua_mpc             = cfg.use_ua_mpc;
    init_scfg.ua_mpc_strength        = cfg.ua_mpc_strength;
    if (!cfg.init_params_file.empty()) {
        if (!p2c::search::load_search_params_file(cfg.init_params_file, init_scfg)) {
            std::fprintf(stderr, "Error: failed to load --init-params-file '%s'\n", cfg.init_params_file.c_str());
            return 1;
        }
    }

    std::vector<p2c::arena::SpsaParamSpec> specs;
    if (group == "group1" || group == "1") {
        specs = p2c::arena::make_spsa_group1_specs(init_scfg);
    } else if (group == "group2" || group == "2") {
        specs = p2c::arena::make_spsa_group2_specs(init_scfg);
    } else if (group == "all") {
        specs = p2c::arena::make_spsa_all_specs(init_scfg);
    } else {
        std::fprintf(stderr, "Error: unknown --group '%s' (expected 1|group1|2|group2|all)\n", group.c_str());
        return 1;
    }

    const size_t train_n      = static_cast<size_t>(std::max(16, ap.get_int("--train-openings", 512)));
    const double max_op_discs = ap.get_double("--max-opening-eval", 4.0);

    bool save_ok = true;
    bool ok = dispatch_eval(mk, weights, [&](const auto& ev) {
        const auto train_ops = p2c::arena::generate_spsa_training_openings(
            ev, holdout_xot, train_n, max_op_discs, cfg.seed ^ 0x4F50454EULL
        );
        std::printf("SPSA[%s]: %zu params, %zu train openings (D4-disjoint from %zu holdout), %d iters x %d pairs (%dT, %dms/g)\n",
                    group.c_str(), specs.size(), train_ops.size(), holdout_xot.size(),
                    cfg.iters, cfg.pairs_per_iter, cfg.num_threads, cfg.game_time_ms);
        const auto res = p2c::arena::run_spsa_tune(ev, mpc_ptr, train_ops, holdout_xot, specs, cfg);
        save_ok = res.save_ok;
        std::printf("SPSA Done: iters=%d/%d games=%d aborted=%d last_mon_elo=%+.1f (%.2fs)\n",
                    res.completed_iters, cfg.iters, res.total_games,
                    res.aborted_early ? 1 : 0, res.last_monitor_elo, res.elapsed_sec);
    }, pwl_p, fg_p);
    return (ok && save_ok) ? 0 : 1;
}


inline int cmd_reanalyze_ring(const ArgParser& ap) {
    auto parse_csv_paths = [](const std::string& raw, std::vector<std::string>& out, size_t max_items) {
        size_t pos = 0;
        while (pos <= raw.size() && out.size() < max_items) {
            const size_t comma = raw.find(',', pos);
            const size_t end = (comma == std::string::npos) ? raw.size() : comma;
            size_t b = pos;
            while (b < end && (raw[b] == ' ' || raw[b] == '\t' || raw[b] == '\r' || raw[b] == '\n')) ++b;
            size_t e = end;
            while (e > b && (raw[e - 1] == ' ' || raw[e - 1] == '\t' || raw[e - 1] == '\r' || raw[e - 1] == '\n')) --e;
            if (e > b) out.emplace_back(raw.substr(b, e - b));
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    };

    p2c::train::ReanalyzeConfig cfg{};
    parse_csv_paths(ap.get_str("--src-rings", ""), cfg.src_rings, 16u);
    cfg.out_ring    = ap.get_str("--out-ring", "");
    cfg.ref_weights = ap.get_str("--weights", "");
    parse_csv_paths(ap.get_str("--committee", ""), cfg.committee_weights, 8u);

    if (cfg.src_rings.empty() || cfg.out_ring.empty() || cfg.ref_weights.empty()) {
        std::fprintf(stderr, "Error: reanalyze-ring requires --src-rings <csv>, --out-ring <path>, and --weights <p2z>\n");
        return 1;
    }
    if (!safe_create_parent_dir(cfg.out_ring)) return 1;

    cfg.ply_min           = std::clamp(ap.get_int("--ply-min", 12), 0, 59);
    cfg.ply_max           = std::clamp(ap.get_int("--ply-max", 41), cfg.ply_min, 59);
    cfg.scan_stride       = std::max(1, ap.get_int("--scan-stride", 1));
    cfg.max_positions     = ap.get_u64("--max-positions", 100000ULL);
    cfg.search_depth      = std::max(1, ap.get_int("--depth", 12));
    cfg.num_threads       = std::max(1, ap.get_int("--threads", 4));
    cfg.tt_mb_per_thread  = static_cast<size_t>(std::max(1, ap.get_int("--tt-mb", 64)));
    cfg.drift_weight      = static_cast<float>(std::clamp(ap.get_double("--drift-weight", 0.50), 0.0, 5.0));
    cfg.close_floor       = static_cast<float>(std::clamp(ap.get_double("--close-floor", 0.25), 0.05, 1.0));
    cfg.gen_id            = static_cast<uint32_t>(std::max(0, ap.get_int("--gen-id", 999)));
    cfg.weight_q8         = static_cast<uint16_t>(std::clamp(ap.get_int("--weight-q8", 256), 1, 65535));
    cfg.exclude_val_mod20 = !ap.has_flag("--include-val");
    cfg.truncate_out      = !ap.has_flag("--append");

    const std::string mpc_p    = ap.get_str("--mpc-csv", "");
    const std::string mo_p     = ap.get_str("--eg-mo", "");
    const std::string mid_mo_p = ap.get_str("--mid-mo", "");
    const std::string params_p = ap.get_str("--params-file", "");
    const double eg_mpc_c0     = ap.get_double("--eg-mpc-c0", 0.0);
    const bool use_local_tt    = !ap.has_flag("--no-local-tt");

    bool mo_ok = true, mid_mo_ok = true;
    cfg.mo_eval     = load_eg_mo_file(mo_p, mo_ok);
    cfg.mid_mo_eval = load_mid_mo_file(mid_mo_p, mid_mo_ok);
    if (!mo_ok || !mid_mo_ok) return 1;

    p2c::search::MpcTable mpc;
    if (!mpc_p.empty()) {
        if (!p2c::train::load_calibrated_mpc(mpc_p, mpc)) {
            std::fprintf(stderr, "Error: failed to load --mpc-csv '%s'\n", mpc_p.c_str());
            return 1;
        }
        if (eg_mpc_c0 > 0.0) {
            mpc.override_param_eg_c0(static_cast<float>(eg_mpc_c0), 1.0f);
        }
        cfg.mpc = &mpc;
    }

    const auto scli = parse_common_search_cli(ap, false, 12);
    auto& sc = cfg.base_search_cfg;
    sc.max_depth              = cfg.search_depth;
    sc.endgame_exact_empties  = scli.endgame_empties;
    sc.endgame_wld_empties    = scli.endgame_wld_empties;
    sc.endgame_mpc_empties    = scli.endgame_mpc_empties;
    sc.endgame_mpc_t          = scli.endgame_mpc_t;
    sc.endgame_mpc_leaf_exact = scli.endgame_mpc_leaf_exact;
    sc.num_threads            = 1;
    sc.mpc_enabled            = (cfg.mpc != nullptr);
    sc.mpc_t_base             = scli.mpc_t_base;
    sc.multi_stage_mpc        = scli.multi_stage_mpc;
    sc.static_mpc             = scli.static_mpc;
    sc.fast_gate              = scli.fast_gate;
    sc.fast_gate_mult         = scli.fast_gate_mult;
    sc.fast_move_order        = scli.fast_move_order;
    sc.midgame_lmr_v2         = scli.midgame_lmr_v2;
    sc.endgame_ladder         = scli.endgame_ladder;
    sc.eg_wld_first           = scli.eg_wld_first;
    sc.cut_asym_mpc           = scli.cut_asym_mpc;
    sc.cut_mpc_t_delta        = scli.cut_mpc_t_delta;
    sc.mid_iir                = scli.mid_iir;
    sc.iir_min_depth          = scli.iir_min_depth;
    sc.mid_multicut           = scli.mid_multicut;
    sc.multicut_m             = scli.multicut_m;
    sc.multicut_c             = scli.multicut_c;
    sc.disable_lmr            = scli.disable_lmr;
    sc.mpc_no_recursive       = scli.mpc_no_recursive;
    sc.mid_mpc_recursive      = scli.mid_mpc_recursive;
    sc.d1_skip_moves_empties  = scli.d1_skip_moves_empties;
    sc.d2_tt_probe            = scli.d2_tt_probe;
    sc.static_mpc_d2_t_offset = scli.static_mpc_d2_t_offset;
    sc.mid_mpc_d3             = scli.mid_mpc_d3;
    sc.mo_1ply_top_k          = scli.mo_1ply_top_k;
    sc.etc_min_depth          = scli.etc_min_depth;
    sc.use_local_tt           = use_local_tt;
    sc.use_corr_hist          = scli.use_corr_hist;
    sc.corr_hist_scale        = scli.corr_hist_scale;
    sc.mpc_tt_store           = scli.mpc_tt_store;
    sc.use_ua_mpc             = scli.use_ua_mpc;
    sc.ua_mpc_strength        = scli.ua_mpc_strength;
    if (!params_p.empty()) {
        if (!p2c::search::load_search_params_file(params_p, sc)) {
            std::fprintf(stderr, "Error: failed to load --params-file '%s'\n", params_p.c_str());
            return 1;
        }
    }

    const auto rep = p2c::train::run_reanalyze_ring(cfg);
    if (!rep.ok) return 1;
    std::printf("ReanalyzeRing: scanned=%llu cands=%llu selected=%llu relabeled=%llu depth=%d T=%d | mean_comm_std=%.3f mean_shift=%.3f | nodes=%llu time=%.2fs (%.1f pos/s)\n",
                static_cast<unsigned long long>(rep.scanned),
                static_cast<unsigned long long>(rep.candidates),
                static_cast<unsigned long long>(rep.selected),
                static_cast<unsigned long long>(rep.relabeled),
                cfg.search_depth,
                cfg.num_threads,
                rep.mean_comm_std,
                rep.mean_abs_shift,
                static_cast<unsigned long long>(rep.total_nodes),
                rep.elapsed_sec,
                (rep.elapsed_sec > 1e-6) ? (static_cast<double>(rep.relabeled) / rep.elapsed_sec) : 0.0);
    return 0;
}

inline void print_usage() {
    std::printf(
        "P2C-Zero (C++17 x ARM64 NEON/SDOT Othello Engine)\n"
        "Usage: p2c_zero <subcommand> [options]\n\n"
        "Subcommands:\n"
        "  selfplay-dcr       Run DCR deep self-play & pair generation into MmapRingBufferV2 (--model eofm_50, --ring-v2, --fast-gate)\n"
        "  gen-open-dag       Build deduplicated opening DAG ring from self-play/XOT (--ring-v2 / --out, --max-ply)\n"
        "  train-p2core       3-stage trainer for L2-resident p2core (64-pat linear + L1 NL head + split uint8 sigma) (--ring-v2, --out, --no-nl-head, --no-sigma)\n"
        "  calibrate-mpc      Calibrate eg_d2 MPC (d=2..16) & endgame MPC (15..30) to CSV (--ring-v2, --pwl-csv, --high-depth-samples, --eg-max, --eg-samples)\n"
        "  train-eg-mo    Train L2-resident 4-pattern EndgameMoEval (.egmo) from v2 ring buffer (--ring-v2, --out, --steps)\n"
        "  train-mid-mo   Train 6-stage 2-Q NEON MidMoEval (.midmo) in parallel from v2 ring buffers (--ring-v2, --ring-v2-dag, --out, --epochs)\n"
        "  arena          Play paired XOT Pentanomial SPRT match (--cand-mpc-csv / --base-mpc-csv, --game-time-ms, --pwl-csv, --endgame-mpc, --endgame-wld, --eg-mo, --multi-mpc, --static-mpc, --fast-gate, --fast-mo, --mid-lmr)\n"
        "  bench-edax     Play XOT benchmark against Edax 4.6/4.7 (--equal-game-time-ms, --equal-move-time-ms, --game-time-ms, --edax-game-time-ms, --edax-move-time-ms, --pwl-csv, --endgame-mpc, --endgame-wld, --eg-mo, --multi-mpc, --static-mpc, --fast-gate, --fast-mo, --mid-lmr)\n"
        "  bench-ffo      Evaluate trained model (and optional --exact solve) on FFO #40-59 (--pwl-csv, --endgame-mpc, --endgame-wld, --eg-mo, --multi-mpc, --static-mpc, --fast-gate, --fast-mo, --mid-lmr)\n"
        "  spsa-tune      Run 4-core in-process SPSA search/TM tuner (--group group1|group2|all, --iters, --pairs, --game-time-ms, --out-final, --out-polyak, --trace-csv)\n"
        "  reanalyze-ring Offline high-disagreement selection & parallel deep-search relabel (--src-rings, --out-ring, --weights, --committee, --depth, --max-positions)\n"
    );
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0) {
        print_usage();
        return (argc < 2) ? 1 : 0;
    }

    const ArgParser ap{argc, argv};
    const std::string sub = argv[1];
    int rc = -1;
    if      (sub == "selfplay-dcr")          rc = cmd_selfplay_dcr(ap);
    else if (sub == "gen-open-dag")          rc = cmd_gen_open_dag(ap);
    else if (sub == "train-p2core")          rc = cmd_train_p2core(ap);
    else if (sub == "calibrate-mpc")         rc = cmd_calibrate_mpc(ap);
    else if (sub == "train-eg-mo")           rc = cmd_train_eg_mo(ap);
    else if (sub == "train-mid-mo")          rc = cmd_train_mid_mo(ap);
    else if (sub == "arena")                 rc = cmd_arena(ap);
    else if (sub == "bench-edax")            rc = cmd_bench_edax(ap);
    else if (sub == "bench-ffo")             rc = cmd_bench_ffo(ap);
    else if (sub == "spsa-tune")             rc = cmd_spsa_tune(ap);
    else if (sub == "reanalyze-ring")        rc = cmd_reanalyze_ring(ap);

    if (rc >= 0) {
        (void)ap.check_unknown_flags();
        return rc;
    }

    std::fprintf(stderr, "Unknown subcommand '%s'\n", sub.c_str());
    print_usage();
    return 1;
}
