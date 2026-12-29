// Responsibility: Self-play, DAG, MPC calibration, P2CoreV3 training, and ring reanalysis CLI commands.
// Contains cmd_selfplay_dcr, cmd_gen_open_dag, cmd_calibrate_mpc, cmd_train_p2core, cmd_reanalyze_ring.

inline int cmd_selfplay_dcr(const ArgParser& ap) {
    ModelKind mk = ModelKind::P2CoreV3;
    const std::string model_str = ap.get_str("--model", "eofm_50");
    if (!parse_model_kind(model_str, mk)) {
        std::fprintf(stderr, "Unknown --model '%s'\n", model_str.c_str());
        return 1;
    }

    const std::string ring_v2_path = ap.get_str("--ring-v2", "replay_v2.ring");
    const uint64_t    ring_cap     = ap.get_u64("--ring-cap", 50000000ULL);
    const bool        truncate         = ap.has_flag("--truncate");
    const bool        record_ownership = ap.has_flag("--record-ownership");
    const std::string weights          = ap.get_str("--weights", "");
    const std::string pool_weights = ap.get_str("--pool-weights", "");
    const std::string mpc_csv      = ap.get_str("--mpc-csv", "");
    const std::string pwl_csv      = ap.get_str("--pwl-csv", "");
    const std::string fg_csv       = ap.get_str("--fg-csv", "");
    const std::string mo_p         = ap.get_str("--eg-mo", "");
    const std::string mid_mo_p     = ap.get_str("--mid-mo", "");

    bool mo_ok = true, mid_mo_ok = true;
    auto mo_eval = load_eg_mo_file(mo_p, mo_ok);
    auto mid_mo_eval = load_mid_mo_file(mid_mo_p, mid_mo_ok);
    if (!mo_ok || !mid_mo_ok) return 1;

    if (!safe_create_parent_dir(ring_v2_path)) return 1;
    const uint64_t open_cap = (is_existing_nonempty_file(ring_v2_path) && !truncate) ? 0ULL : ring_cap;
    p2c::train::MmapRingBufferV2 ring_v2;
    if (!ring_v2.open(ring_v2_path, open_cap, truncate, false, record_ownership)) {
        std::fprintf(stderr, "Error: cannot open v2 ring buffer '%s'\n", ring_v2_path.c_str());
        return 1;
    }

    p2c::search::MpcTable mpc;
    const p2c::search::MpcTable* mpc_ptr = nullptr;
    if (!mpc_csv.empty()) {
        if (!p2c::train::load_calibrated_mpc(mpc_csv, mpc)) {
            std::fprintf(stderr, "Error: failed to load --mpc-csv '%s'\n", mpc_csv.c_str());
            return 1;
        }
        mpc_ptr = &mpc;
    }

    p2c::train::DcrSelfPlayConfig dcfg{};
    dcfg.num_threads       = std::max(1, ap.get_int("--threads", 4));
    dcfg.num_games         = ap.get_int("--games", 1000);
    dcfg.tt_mb_per_thread  = static_cast<size_t>(std::max(1, ap.get_int("--tt-mb", 64)));
    dcfg.d_fast            = ap.get_int("--d-fast", 5);
    dcfg.d_mid             = ap.get_int("--d-mid", 10);
    dcfg.p_mid             = static_cast<float>(ap.get_double("--p-mid", 0.0));
    dcfg.d_mid_mpc_t       = static_cast<float>(ap.get_double("--d-mid-mpc-t", 1.65));
    dcfg.d_deep            = ap.get_int("--d-deep", 12);
    dcfg.d_deep_mpc        = ap.has_flag("--d-deep-mpc");
    dcfg.d_deep_mpc_t      = static_cast<float>(ap.get_double("--d-deep-mpc-t", 2.2));
    dcfg.mpc_t_base        = static_cast<float>(ap.get_double("--mpc-t-base", 1.55));
    dcfg.mpc_dyn_t         = !ap.has_flag("--no-dyn-t");
    dcfg.p_deep            = static_cast<float>(ap.get_double("--p-deep", 0.25));
    dcfg.eg_anchor_empties = ap.get_int("--eg-anchor", 20);
    dcfg.td_lambda         = static_cast<float>(ap.get_double("--td-lambda", 0.75));
    dcfg.clean_v3             = ap.has_flag("--clean-v3");
    dcfg.clean_v4             = ap.has_flag("--clean-v4");
    dcfg.clean_v5             = ap.has_flag("--clean-v5");
    dcfg.clean_v6             = ap.has_flag("--clean-v6");
    dcfg.fork_prob            = static_cast<float>(ap.get_double("--fork-prob", dcfg.clean_v6 ? 0.20 : 0.25));
    dcfg.pool_prob            = static_cast<float>(ap.get_double("--pool-prob", dcfg.clean_v6 ? 0.40 : 0.20));
    dcfg.fast_gate            = ap.has_flag("--fast-gate");
    dcfg.fast_gate_mult       = static_cast<float>(std::clamp(ap.get_double("--fast-gate-mult", 2.5), 0.1, 10.0));
    const bool enable_lmr     = ap.has_flag("--enable-lmr") || ap.has_flag("--mid-lmr");
    dcfg.disable_lmr          = ap.has_flag("--no-lmr") ? true : !enable_lmr;
    dcfg.ood_leaves_per_game  = ap.get_int("--ood-leaves", dcfg.clean_v6 ? 2 : 0);
    dcfg.mid_ood_depth        = ap.get_int("--mid-ood-depth", 8);
    dcfg.mid_ood_mpc_t        = static_cast<float>(ap.get_double("--mid-ood-mpc-t", 1.80));
    dcfg.pv_leaves_per_game   = ap.get_int("--pv-leaves", 2);
    dcfg.pv_leaf_depth        = ap.get_int("--pv-leaf-depth", 6);
    dcfg.early_abort_diff     = ap.get_int("--early-abort-diff", (dcfg.clean_v4 || dcfg.clean_v5 || dcfg.clean_v6) ? 36 : 28);
    dcfg.deviate_prob         = static_cast<float>(ap.get_double("--deviate-prob", dcfg.clean_v6 ? 0.30 : (dcfg.clean_v5 ? 0.35 : 0.30)));
    dcfg.deviate_max_gap_disc = ap.get_int("--deviate-max-gap", dcfg.clean_v6 ? 2 : (dcfg.clean_v5 ? 3 : 2));
    dcfg.pair_prob            = static_cast<float>(ap.get_double("--pair-prob", (dcfg.clean_v5 || dcfg.clean_v6) ? 0.30 : 0.25));
    dcfg.min_record_ply       = ap.get_int("--min-record-ply", (dcfg.clean_v5 || dcfg.clean_v6) ? 9 : 0);
    const bool no_eg_ood      = ap.has_flag("--no-eg-ood");
    dcfg.eg_ood_probe         = (!no_eg_ood) && (dcfg.clean_v5 || dcfg.clean_v6);
    dcfg.eg_ood_prob          = no_eg_ood ? 0.0f : static_cast<float>(ap.get_double("--eg-ood-prob", 0.35));
    dcfg.reuse_eg_tt          = ap.has_flag("--reuse-eg-tt");
    dcfg.raw_td_target        = ap.has_flag("--raw-td-target");
    dcfg.gen_id            = static_cast<uint16_t>(ap.get_int("--gen", 0));
    dcfg.seed              = ap.get_u64("--seed", 0xD0C20001ULL);
    dcfg.mid_mpc_d3        = !ap.has_flag("--no-mid-mpc-d3");
    dcfg.mo_1ply_top_k     = ap.get_int("--mo-1ply-top-k", 5);
    dcfg.etc_min_depth     = ap.get_int("--etc-min-depth", 6);
    dcfg.use_rgsc          = ap.has_flag("--rgsc");
    dcfg.rgsc_tau          = static_cast<float>(ap.get_double("--rgsc-tau", 2.0));
    dcfg.rgsc_min_regret   = static_cast<float>(ap.get_double("--rgsc-min-regret", 3.0));
    dcfg.rgsc_ema_alpha    = static_cast<float>(ap.get_double("--rgsc-ema", 0.35));
    dcfg.use_pfsp          = ap.has_flag("--pfsp");
    dcfg.pfsp_power        = static_cast<float>(ap.get_double("--pfsp-power", 2.0));
    dcfg.ts_per_move       = ap.get_int("--ts-per-move", 0);
    dcfg.ts_min_depth      = ap.get_int("--ts-min-depth", 4);
    dcfg.ts_max_per_game   = ap.get_int("--ts-max-per-game", 24);
    dcfg.record_ownership  = record_ownership;
    dcfg.mo_eval           = mo_eval;
    dcfg.mid_mo_eval       = mid_mo_eval;

    std::vector<std::string> pool_paths;
    if (!pool_weights.empty()) {
        size_t pos = 0;
        while (pos <= pool_weights.size()) {
            const size_t comma = pool_weights.find(',', pos);
            std::string tok = (comma == std::string::npos)
                ? pool_weights.substr(pos)
                : pool_weights.substr(pos, comma - pos);
            const size_t b = tok.find_first_not_of(" \t\r\n");
            if (b != std::string::npos) {
                const size_t e = tok.find_last_not_of(" \t\r\n");
                pool_paths.push_back(tok.substr(b, e - b + 1));
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }

    p2c::train::ForkQueue fork_q;
    bool pool_ok = true;
    bool ok = dispatch_eval(mk, weights, [&](const auto& ev) {
        using EvalType = std::decay_t<decltype(ev)>;
        std::vector<EvalType> pool_evals;
        pool_evals.reserve(pool_paths.size());
        for (const auto& pp : pool_paths) {
            if (!append_pool_eval_same_type<EvalType>(mk, pp, pwl_csv, fg_csv, pool_evals)) {
                pool_ok = false;
                return;
            }
        }
        const auto st = p2c::train::run_selfplay_dcr(ev, pool_evals, mpc_ptr, ring_v2, &fork_q, dcfg);
        ring_v2.sync();
        const double mnps = (st.elapsed_sec > 0.0)
            ? (static_cast<double>(st.total_nodes) / (st.elapsed_sec * 1.0e6)) : 0.0;
        std::printf("SelfPlayDCR[%s]: games=%llu samples=%llu (deep_root=%llu leaf=%llu ood=%llu eg_ood=%llu pairs=%llu exact=%llu fork=%llu pool=%llu ts=%llu rgsc=%llu own=%llu) | ring_size=%llu | %.2f games/s, %.0f samples/s, %.2f MNPS (%.2fs)\n",
                    model_kind_name(mk),
                    static_cast<unsigned long long>(st.games_completed),
                    static_cast<unsigned long long>(st.samples_written),
                    static_cast<unsigned long long>(st.deep_root_samples),
                    static_cast<unsigned long long>(st.leaf_samples),
                    static_cast<unsigned long long>(st.ood_leaf_samples),
                    static_cast<unsigned long long>(st.eg_ood_samples),
                    static_cast<unsigned long long>(st.pair_count),
                    static_cast<unsigned long long>(st.exact_samples),
                    static_cast<unsigned long long>(st.fork_starts),
                    static_cast<unsigned long long>(st.pool_games),
                    static_cast<unsigned long long>(st.ts_samples),
                    static_cast<unsigned long long>(st.rgsc_inserts),
                    static_cast<unsigned long long>(st.own_samples),
                    static_cast<unsigned long long>(ring_v2.size()),
                    st.games_per_sec(), st.samples_per_sec(), mnps, st.elapsed_sec);
        if (dcfg.use_pfsp && !st.pfsp_snapshot.empty()) {
            std::printf("  PFSP pool:");
            for (size_t j = 0; j < st.pfsp_snapshot.size(); ++j) {
                const auto& e = st.pfsp_snapshot[j];
                const double g_w = std::max(0.0, e.wins - 2.0);
                const double g_d = std::max(0.0, e.draws);
                const double g_l = std::max(0.0, e.losses - 2.0);
                const double tot = g_w + g_d + g_l;
                const double wr  = (tot > 0.0) ? ((g_w + 0.5 * g_d) / tot * 100.0) : 50.0;
                std::printf(" opp%zu=%.0f/%.0f/%.0f(%.1f%%)", j, g_w, g_d, g_l, wr);
            }
            std::printf("\n");
        }
    }, pwl_csv, fg_csv);
    ring_v2.close();
    return (ok && pool_ok) ? 0 : 1;
}

inline int cmd_gen_open_dag(const ArgParser& ap) {
    ModelKind mk = ModelKind::P2CoreV3;
    const std::string model_str = ap.get_str("--model", "p2core_v2");
    if (!parse_model_kind(model_str, mk)) {
        std::fprintf(stderr, "Unknown --model '%s'\n", model_str.c_str());
        return 1;
    }

    const std::string out_alias    = ap.get_str("--out", "open_dag.ring");
    const std::string ring_v2_path = ap.get_str("--ring-v2", out_alias);
    const uint64_t    ring_cap     = ap.get_u64("--ring-cap", 500000ULL);
    const bool        truncate     = !ap.has_flag("--no-truncate");
    const std::string weights      = ap.get_str("--weights", "");
    const std::string mpc_csv      = ap.get_str("--mpc-csv", "");
    const std::string pwl_csv      = ap.get_str("--pwl-csv", "");
    const std::string fg_csv       = ap.get_str("--fg-csv", "");

    if (!safe_create_parent_dir(ring_v2_path)) return 1;
    const uint64_t open_cap = (is_existing_nonempty_file(ring_v2_path) && !truncate) ? 0ULL : ring_cap;
    p2c::train::MmapRingBufferV2 ring_v2;
    if (!ring_v2.open(ring_v2_path, open_cap, truncate, false)) {
        std::fprintf(stderr, "Error: cannot open v2 ring buffer '%s'\n", ring_v2_path.c_str());
        return 1;
    }

    p2c::search::MpcTable mpc;
    const p2c::search::MpcTable* mpc_ptr = nullptr;
    if (!mpc_csv.empty()) {
        if (!p2c::train::load_calibrated_mpc(mpc_csv, mpc)) {
            std::fprintf(stderr, "Error: failed to load --mpc-csv '%s'\n", mpc_csv.c_str());
            return 1;
        }
        mpc_ptr = &mpc;
    }

    p2c::train::OpenDagConfig dcfg{};
    dcfg.max_ply          = ap.get_int("--max-ply", 8);
    dcfg.leaf_depth       = ap.get_int("--depth", 12);
    dcfg.mpc_t            = static_cast<float>(ap.get_double("--mpc-t", 2.0));
    dcfg.disable_lmr      = !ap.has_flag("--enable-lmr");
    dcfg.num_threads      = std::max(1, ap.get_int("--threads", 4));
    dcfg.tt_mb_per_thread = static_cast<size_t>(std::max(1, ap.get_int("--tt-mb", 64)));
    dcfg.gen_id           = static_cast<uint16_t>(ap.get_int("--gen", 9));

    bool ok = dispatch_eval(mk, weights, [&](const auto& ev) {
        const auto st = p2c::train::generate_open_dag_ring(ev, mpc_ptr, ring_v2, dcfg);
        ring_v2.sync();
        const double mnps = (st.elapsed_sec > 0.0)
            ? (static_cast<double>(st.total_nodes_searched) / (st.elapsed_sec * 1.0e6)) : 0.0;
        std::printf("OpenDAG[%s]: max_ply=%d nodes=%llu (internal=%llu leaves=%llu) pairs=%llu | d=%d mpc_t=%.2f | %.2f MNPS (%.2fs)\n",
                    model_kind_name(mk),
                    st.max_ply,
                    static_cast<unsigned long long>(st.total_nodes),
                    static_cast<unsigned long long>(st.internal_nodes),
                    static_cast<unsigned long long>(st.leaf_nodes),
                    static_cast<unsigned long long>(st.pair_count),
                    dcfg.leaf_depth,
                    static_cast<double>(dcfg.mpc_t),
                    mnps,
                    st.elapsed_sec);
    }, pwl_csv, fg_csv);
    ring_v2.close();
    return ok ? 0 : 1;
}

inline int cmd_calibrate_mpc(const ArgParser& ap) {
    ModelKind mk = ModelKind::P2CoreV3;
    const std::string model_str = ap.get_str("--model", "cand_b8");
    if (!parse_model_kind(model_str, mk)) return 1;

    const std::string weights   = ap.get_str("--weights", "");
    const std::string pwl_csv   = ap.get_str("--pwl-csv", "");
    const std::string fg_csv    = ap.get_str("--fg-csv", "");
    const std::string ring_path = ap.get_str("--ring", "replay.ring");
    const std::string ring_v2_p = ap.get_str("--ring-v2", "");
    const uint64_t    ring_cap  = ap.get_u64("--ring-cap", 1000000ULL);
    const std::string out_csv   = ap.get_str("--out", "mpc_cal.csv");

    std::vector<p2c::train::TrainingSample> pool;
    p2c::train::MmapRingBuffer ring;
    p2c::train::MmapRingBufferV2 ring_v2;
    if (!ring_v2_p.empty()) {
        const uint64_t v2_cap = ap.has_flag("--ring-cap") ? ring_cap : 0ULL;
        if (!ring_v2.open(ring_v2_p, v2_cap, false, true) || ring_v2.size() == 0) {
            std::fprintf(stderr, "Error: v2 ring buffer '%s' missing or empty\n", ring_v2_p.c_str());
            return 1;
        }
        pool = p2c::train::collect_calib_pool_v2(ring_v2, 120000);
    } else {
        const uint64_t v1_cap = ap.has_flag("--ring-cap") ? ring_cap : 0ULL;
        if (ring.open(ring_path, v1_cap, false) && ring.size() > 0) {
            pool = p2c::train::collect_calib_pool(ring, 100000);
        }
    }
    if (pool.empty()) {
        // Fallback: generate XOT midgame rollouts for calibration
        auto ops = p2c::arena::generate_xot_openings(256, 0xC411B00ULL);
        for (const auto& op : ops) {
            p2c::Board b = op.board;
            int ply = op.ply;
            for (int step = 0; step < 36; ++step) {
                uint64_t m = p2c::bb::get_moves(b.P, b.O);
                if (!m) {
                    if (!p2c::bb::get_moves(b.O, b.P)) break;
                    b = p2c::apply_pass(b);
                    continue;
                }
                pool.push_back(p2c::train::TrainingSample{
                    b.P, b.O, 0, 0, static_cast<uint8_t>(ply), 0, 0, 0
                });
                const int sq = p2c::bb::ctz(m);
                b = p2c::apply_move(b, sq, p2c::bb::calc_flip(b.P, b.O, sq));
                ++ply;
            }
        }
    }

    p2c::train::MpcCalibConfig mcfg{};
    const int def_mpc_d       = (mk == ModelKind::P2CoreV3 || mk == ModelKind::P2CoreV3Lin) ? 16 : 8;
    mcfg.max_depth            = ap.get_int("--max-depth", def_mpc_d);
    mcfg.samples_per_bucket   = ap.get_int("--samples-per-bucket", 384);
    mcfg.high_depth_samples   = ap.get_int("--high-depth-samples", 0);
    mcfg.num_threads          = ap.get_int("--threads", 4);
    mcfg.calibrate_endgame    = !ap.has_flag("--no-eg-calib");
    mcfg.eg_max_empties       = ap.get_int("--eg-max", 22);
    mcfg.eg_samples_per_empty = ap.get_int("--eg-samples", 192);
    mcfg.eg_k_scale           = static_cast<float>(ap.get_double("--eg-k-scale", 0.78));
    mcfg.eg_use_pava          = ap.has_flag("--eg-pava");

    bool saved_ok = false;
    bool ok = dispatch_eval(mk, weights, [&](const auto& ev) {
        const auto cr = p2c::train::calibrate_mpc(ev, pool, out_csv, mcfg);
        saved_ok = cr.saved;
        std::printf("CalibrateMPC[%s]: saved=%d pairs_fitted=%d eg_pairs_fitted=%d nodes=%llu (%.2fs) -> %s\n",
                    model_kind_name(mk), cr.saved ? 1 : 0, cr.pairs_fitted, cr.eg_pairs_fitted,
                    static_cast<unsigned long long>(cr.nodes), cr.elapsed_sec, out_csv.c_str());
        if constexpr (std::decay_t<decltype(ev)>::kHasFastGate) {
            std::printf("FastGateSigma(discs)=[%.2f, %.2f, %.2f, %.2f, %.2f, %.2f]\n",
                        cr.fast_gate_sigma[0] / 128.0f, cr.fast_gate_sigma[1] / 128.0f,
                        cr.fast_gate_sigma[2] / 128.0f, cr.fast_gate_sigma[3] / 128.0f,
                        cr.fast_gate_sigma[4] / 128.0f, cr.fast_gate_sigma[5] / 128.0f);
        }
    }, pwl_csv, fg_csv);
    return (ok && saved_ok) ? 0 : 1;
}


inline int cmd_train_p2core(const ArgParser& ap) {
    const std::string ring_v2_p        = ap.get_str("--ring-v2", "");
    const std::string ring_v2_extra_p  = ap.get_str("--ring-v2-extra", "");
    const std::string ring_v2_extra2_p = ap.get_str("--ring-v2-extra2", "");
    const std::string ring_v2_extra3_p = ap.get_str("--ring-v2-extra3", "");
    const std::string ring_v2_extra4_p = ap.get_str("--ring-v2-extra4", "");
    const std::string ring_v2_dag_p    = ap.get_str("--ring-v2-dag", "");
    const std::string arch            = ap.get_str("--arch", "v1");
    const std::string out_p2z         = ap.get_str("--out", "p2core_v1.p2z");
    const uint64_t    ring_cap        = ap.get_u64("--ring-cap", 0ULL);
    if (ring_v2_p.empty()) {
        std::fprintf(stderr, "Error: train-p2core requires --ring-v2 <path>\n");
        return 1;
    }
    if (arch != "v1" && arch != "v2" && arch != "v3" && arch != "v4") {
        std::fprintf(stderr, "Error: train-p2core --arch must be 'v1', 'v2', 'v3', or 'v4' (got '%s')\n", arch.c_str());
        return 1;
    }
    p2c::train::MmapRingBufferV2 ring_v2;
    if (!ring_v2.open(ring_v2_p, ring_cap, false, true) || ring_v2.size() == 0) {
        std::fprintf(stderr, "Error: failed to open v2 ring buffer '%s'\n", ring_v2_p.c_str());
        return 1;
    }
    p2c::train::MmapRingBufferV2 ring_v2_extra;
    const p2c::train::MmapRingBufferV2* extra_ptr = nullptr;
    if (!ring_v2_extra_p.empty()) {
        if (!ring_v2_extra.open(ring_v2_extra_p, 0ULL, false, true) || ring_v2_extra.size() == 0) {
            std::fprintf(stderr, "Error: failed to open extra v2 ring buffer '%s'\n", ring_v2_extra_p.c_str());
            return 1;
        }
        extra_ptr = &ring_v2_extra;
    }
    p2c::train::MmapRingBufferV2 ring_v2_extra2;
    const p2c::train::MmapRingBufferV2* extra2_ptr = nullptr;
    if (!ring_v2_extra2_p.empty()) {
        if (!ring_v2_extra2.open(ring_v2_extra2_p, 0ULL, false, true) || ring_v2_extra2.size() == 0) {
            std::fprintf(stderr, "Error: failed to open extra2 v2 ring buffer '%s'\n", ring_v2_extra2_p.c_str());
            return 1;
        }
        extra2_ptr = &ring_v2_extra2;
    }
    p2c::train::MmapRingBufferV2 ring_v2_extra3;
    const p2c::train::MmapRingBufferV2* extra3_ptr = nullptr;
    if (!ring_v2_extra3_p.empty()) {
        if (!ring_v2_extra3.open(ring_v2_extra3_p, 0ULL, false, true) || ring_v2_extra3.size() == 0) {
            std::fprintf(stderr, "Error: failed to open extra3 v2 ring buffer '%s'\n", ring_v2_extra3_p.c_str());
            return 1;
        }
        extra3_ptr = &ring_v2_extra3;
    }
    p2c::train::MmapRingBufferV2 ring_v2_extra4;
    const p2c::train::MmapRingBufferV2* extra4_ptr = nullptr;
    if (!ring_v2_extra4_p.empty()) {
        if (!ring_v2_extra4.open(ring_v2_extra4_p, 0ULL, false, true) || ring_v2_extra4.size() == 0) {
            std::fprintf(stderr, "Error: failed to open extra4 v2 ring buffer '%s'\n", ring_v2_extra4_p.c_str());
            return 1;
        }
        extra4_ptr = &ring_v2_extra4;
    }
    p2c::train::MmapRingBufferV2 ring_v2_dag;
    const p2c::train::MmapRingBufferV2* dag_ptr = nullptr;
    if (!ring_v2_dag_p.empty()) {
        if (!ring_v2_dag.open(ring_v2_dag_p, 0ULL, false, true) || ring_v2_dag.size() == 0) {
            std::fprintf(stderr, "Error: failed to open dag v2 ring buffer '%s'\n", ring_v2_dag_p.c_str());
            return 1;
        }
        dag_ptr = &ring_v2_dag;
    }
    if (!safe_create_parent_dir(out_p2z)) return 1;

    p2c::train::P2CoreTrainConfig cfg{};
    cfg.num_threads   = ap.get_int("--threads", 4);
    cfg.batch_size    = ap.get_int("--batch", 4096);
    cfg.num_stages    = ap.get_int("--num-stages", 22);
    if (cfg.num_stages != 22 && cfg.num_stages != 60) {
        std::fprintf(stderr, "Error: train-p2core --num-stages must be 22 or 60 (got %d)\n", cfg.num_stages);
        return 1;
    }
    cfg.phase1_epochs = ap.get_int("--phase1-epochs", 6);
    cfg.phase2_epochs = ap.get_int("--phase2-epochs", 4);
    cfg.sigma_epochs  = ap.get_int("--sigma-epochs", 6);
    cfg.p1_lr_start   = static_cast<float>(ap.get_double("--p1-lr", 0.025));
    cfg.p1_lr_end     = static_cast<float>(ap.get_double("--p1-lr-end", 0.001));
    cfg.p2_lr_start   = static_cast<float>(ap.get_double("--p2-lr", 0.010));
    cfg.p2_lr_end     = static_cast<float>(ap.get_double("--p2-lr-end", 0.001));
    cfg.sigma_lr      = static_cast<float>(ap.get_double("--sigma-lr", 0.025));
    cfg.l2_reg        = static_cast<float>(ap.get_double("--l2-reg", 2.5e-4));
    cfg.parent_l2_reg = static_cast<float>(ap.get_double("--parent-l2-reg", 1.0e-4));
    cfg.wd_mid22      = static_cast<float>(ap.get_double("--wd-mid22", 1.5e-4));
    cfg.wd_fine60     = static_cast<float>(ap.get_double("--wd-fine60", 4.0e-4));
    cfg.pair_weight   = static_cast<float>(ap.get_double("--pair-weight", 0.25));
    cfg.gen_half_life = static_cast<float>(ap.get_double("--gen-half-life", 0.0));
    cfg.gen_min_weight = static_cast<float>(ap.get_double("--gen-min-weight", 0.20));
    cfg.use_wdl_loss   = !ap.has_flag("--no-wdl-loss");
    cfg.recent_ratio   = static_cast<float>(ap.get_double("--recent-ratio", 0.0));
    cfg.recent_window  = ap.get_u64("--recent-window", 0ULL);
    cfg.train_nl_head  = !ap.has_flag("--no-nl-head");
    cfg.train_sigma   = !ap.has_flag("--no-sigma");
    cfg.apply_unit_slope     = ap.has_flag("--unit-slope");
    const std::string opt_str = ap.get_str("--optimizer", "adamw");
    if (opt_str != "adamw" && opt_str != "pcg") {
        std::fprintf(stderr, "Error: train-p2core --optimizer must be 'adamw' or 'pcg' (got '%s')\n", opt_str.c_str());
        return 1;
    }
    cfg.use_pcg              = (opt_str == "pcg");
    cfg.pcg_outer            = ap.get_int("--pcg-outer", 6);
    cfg.pcg_inner            = ap.get_int("--pcg-inner", 12);
    cfg.tail_window          = ap.get_u64("--tail-window", 0ULL);
    cfg.old_weight           = static_cast<float>(ap.get_double("--old-weight", 0.25));
    cfg.d4_leaf_weight       = static_cast<float>(ap.get_double("--d4-leaf-weight", 0.15));
    cfg.skip_d4_leaves       = ap.has_flag("--skip-d4-leaves");
    cfg.pcg_close_weight     = ap.has_flag("--pcg-close-weight");
    cfg.pcg_wdl_alpha        = static_cast<float>(ap.get_double("--pcg-wdl-alpha", 0.15));
    cfg.pcg_lam0             = static_cast<float>(ap.get_double("--pcg-lam0", 3.0));
    cfg.pcg_lameven          = static_cast<float>(ap.get_double("--pcg-lameven", 16.0));
    cfg.pcg_lamodd           = static_cast<float>(ap.get_double("--pcg-lamodd", 2.0));
    cfg.pcg_hier             = !ap.has_flag("--no-pcg-hier");
    cfg.pcg_multiscale       = !ap.has_flag("--no-pcg-multiscale");
    cfg.pcg_child_thomas     = !ap.has_flag("--no-pcg-child-thomas");
    const bool ms            = cfg.pcg_multiscale;
    cfg.pcg_lam0_glob_p      = static_cast<float>(ap.get_double("--pcg-lam0-glob-p", 0.5));
    cfg.pcg_lam0_glob_c      = static_cast<float>(ap.get_double("--pcg-lam0-glob-c", 3.0));
    cfg.pcg_lam0_c6_p        = static_cast<float>(ap.get_double("--pcg-lam0-c6-p", 2.0));
    cfg.pcg_lam0_c6_c        = static_cast<float>(ap.get_double("--pcg-lam0-c6-c", 10.0));
    cfg.pcg_lam_c6_adj       = static_cast<float>(ap.get_double("--pcg-lam-c6-adj", 12.0));
    cfg.pcg_lam0_parent      = static_cast<float>(ap.get_double("--pcg-lam0-parent", ms ? 6.0 : 1.0));
    cfg.pcg_lameven_parent   = static_cast<float>(ap.get_double("--pcg-lameven-parent", 30.0));
    cfg.pcg_lam0_child       = static_cast<float>(ap.get_double("--pcg-lam0-child", ms ? 24.0 : 6.0));
    cfg.pcg_lameven_child    = static_cast<float>(ap.get_double("--pcg-lameven-child", 24.0));
    cfg.pcg_lam0_small       = static_cast<float>(ap.get_double("--pcg-lam0-small", ms ? 8.0 : 2.0));
    cfg.pcg_lam0_surplus     = static_cast<float>(ap.get_double("--pcg-lam0-surplus", 0.75));
    cfg.pcg_pair_bounded     = !ap.has_flag("--pcg-pair-legacy");
    cfg.pcg_pair_weight      = static_cast<float>(ap.get_double("--pcg-pair-weight", 0.25));
    cfg.pcg_pair_delta       = static_cast<float>(ap.get_double("--pcg-pair-delta", 2.0));
    cfg.pcg_pair_over_eps    = static_cast<float>(ap.get_double("--pcg-pair-over-eps", 0.10));
    cfg.pcg_pair_tau         = static_cast<float>(ap.get_double("--pcg-pair-tau", 3.0));
    cfg.continuous_w_fin     = !ap.has_flag("--legacy-w-fin");
    cfg.extra_tail_window    = ap.get_u64("--extra-tail-window", 0ULL);
    cfg.extra_weight         = static_cast<float>(ap.get_double("--extra-weight", 1.0));
    cfg.extra_skip_d4_leaves = ap.has_flag("--extra-skip-d4-leaves");
    cfg.extra2_tail_window   = ap.get_u64("--extra2-tail-window", 0ULL);
    cfg.extra2_weight        = static_cast<float>(ap.get_double("--extra2-weight", 1.0));
    cfg.extra2_skip_d4_leaves = ap.has_flag("--extra2-skip-d4-leaves");
    cfg.extra3_tail_window    = ap.get_u64("--extra3-tail-window", 0ULL);
    cfg.extra3_weight         = static_cast<float>(ap.get_double("--extra3-weight", 1.0));
    cfg.extra3_skip_d4_leaves = ap.has_flag("--extra3-skip-d4-leaves");
    cfg.extra4_tail_window    = ap.get_u64("--extra4-tail-window", 0ULL);
    cfg.extra4_weight         = static_cast<float>(std::clamp(ap.get_double("--extra4-weight", 1.0), 0.0, 10.0));
    cfg.extra4_skip_d4_leaves = ap.has_flag("--extra4-skip-d4-leaves");
    cfg.extra4_skip_distill   = ap.has_flag("--extra4-no-distill");
    cfg.no_d4_leaf_boost     = ap.has_flag("--no-d4-leaf-boost");
    cfg.dag_weight           = static_cast<float>(ap.get_double("--dag-weight", 1.0));
    cfg.dag_replace_ply      = ap.get_int("--dag-replace-ply", 9);
    cfg.mlp_kappa            = static_cast<float>(ap.get_double("--mlp-kappa", -1.0));
    cfg.mlp_map_inner        = ap.get_int("--mlp-map-inner", 10);
    cfg.enable_qat           = !ap.has_flag("--no-qat");
    cfg.qat_epochs           = ap.get_int("--qat-epochs", 2);
    cfg.qat_lr_start         = static_cast<float>(ap.get_double("--qat-lr", 0.004));
    cfg.qat_lr_end           = static_cast<float>(ap.get_double("--qat-lr-end", 0.0004));
    cfg.qat_pair_weight      = static_cast<float>(ap.get_double("--qat-pair-weight", 0.40));
    cfg.qat_anchor_reg       = static_cast<float>(ap.get_double("--qat-anchor-reg", 5.0e-4));
    cfg.qat_sat_penalty      = static_cast<float>(ap.get_double("--qat-sat-penalty", 0.05));
    cfg.qat_stage_shifts     = !ap.has_flag("--no-qat-stage-shifts");
    cfg.use_rcr_pair         = ap.has_flag("--rcr-pair");
    cfg.eg_weight_scale      = static_cast<float>(std::clamp(ap.get_double("--eg-weight-scale", 1.0), 0.0, 2.0));
    cfg.treestrap_weight     = static_cast<float>(std::clamp(ap.get_double("--treestrap-weight", 0.50), 0.0, 2.0));
    cfg.train_folded_fm      = ap.has_flag("--folded-fm");
    cfg.fm_rank              = ap.get_int("--fm-rank", 16);
    if (cfg.fm_rank != 8 && cfg.fm_rank != 16) {
        std::fprintf(stderr, "Error: --fm-rank must be 8 or 16 (got %d)\n", cfg.fm_rank);
        return 1;
    }
    cfg.fm_epochs            = ap.get_int("--fm-epochs", 3);
    cfg.fm_lr_start          = static_cast<float>(ap.get_double("--fm-lr", 0.015));
    cfg.fm_lr_end            = static_cast<float>(ap.get_double("--fm-lr-end", 0.001));
    cfg.fm_l2_reg            = static_cast<float>(ap.get_double("--fm-l2", 5.0e-4));
    cfg.fm_hl_weight         = static_cast<float>(ap.get_double("--fm-hl-weight", 0.15));
    cfg.fm_joint_epochs       = std::max(0, ap.get_int("--fm-joint-epochs", 0));
    cfg.fm_joint_lr_start     = static_cast<float>(ap.get_double("--fm-joint-lr", 0.002));
    cfg.fm_joint_lr_end       = static_cast<float>(ap.get_double("--fm-joint-lr-end", 0.0003));
    cfg.fm_joint_lin_lr_ratio = static_cast<float>(std::clamp(ap.get_double("--fm-joint-lin-ratio", 0.20), 0.01, 1.0));
    cfg.fm_joint_anchor_reg   = static_cast<float>(std::clamp(ap.get_double("--fm-joint-anchor", 5.0e-4), 0.0, 0.1));
    cfg.fm_v2_head            = ap.has_flag("--fm-v2-head");
    cfg.fm_joint_pair_weight  = static_cast<float>(std::clamp(ap.get_double("--fm-joint-pair-weight", 0.30), 0.0, 4.0));
    cfg.fm_own_weight         = static_cast<float>(std::clamp(ap.get_double("--fm-own-weight", 0.0), 0.0, 2.0));
    cfg.train_dual_screlu     = ap.has_flag("--dual-screlu");
    cfg.train_hybrid_v5       = ap.has_flag("--train-hybrid-v5");
    cfg.ds_exact_mob          = !ap.has_flag("--no-exact-mob");
    cfg.ds_rank               = ap.get_int("--ds-rank", 16);
    if (cfg.ds_rank != 16 && cfg.ds_rank != 32) {
        std::fprintf(stderr, "Error: --ds-rank must be 16 or 32 (got %d)\n", cfg.ds_rank);
        return 1;
    }
    cfg.ds_l2                 = ap.has_flag("--ds-l2");
    cfg.ds_pat8               = ap.has_flag("--ds-pat8");
    if ((cfg.ds_l2 || cfg.ds_pat8) && (!cfg.train_dual_screlu || cfg.ds_rank != 32)) {
        std::fprintf(stderr, "Error: --ds-l2 and --ds-pat8 require --dual-screlu --ds-rank 32\n");
        return 1;
    }
    if (cfg.ds_pat8 && arch != "v3") {
        std::fprintf(stderr, "Error: --ds-pat8 requires --arch v3\n");
        return 1;
    }
    if (cfg.train_hybrid_v5 && arch != "v3") {
        std::fprintf(stderr, "Error: --train-hybrid-v5 requires --arch v3\n");
        return 1;
    }
    if ((cfg.train_folded_fm && cfg.train_dual_screlu) ||
        (cfg.train_hybrid_v5 && (cfg.train_folded_fm || cfg.train_dual_screlu))) {
        std::fprintf(stderr, "Error: --folded-fm, --dual-screlu, and --train-hybrid-v5 are mutually exclusive\n");
        return 1;
    }
    {
        const std::string dt_raw = ap.get_str("--distill-teachers", "");
        if (!dt_raw.empty()) {
            size_t pos = 0;
            while (pos <= dt_raw.size() && cfg.distill_teachers.size() < 8u) {
                const size_t comma = dt_raw.find(',', pos);
                const size_t end = (comma == std::string::npos) ? dt_raw.size() : comma;
                size_t b = pos;
                while (b < end && (dt_raw[b] == ' ' || dt_raw[b] == '\t' || dt_raw[b] == '\r' || dt_raw[b] == '\n')) ++b;
                size_t e = end;
                while (e > b && (dt_raw[e - 1] == ' ' || dt_raw[e - 1] == '\t' || dt_raw[e - 1] == '\r' || dt_raw[e - 1] == '\n')) --e;
                if (e > b) cfg.distill_teachers.emplace_back(dt_raw.substr(b, e - b));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
    }
    cfg.distill_alpha        = static_cast<float>(std::clamp(ap.get_double("--distill-alpha", 0.50), 0.0, 0.95));
    cfg.distill_tau_u        = static_cast<float>(std::clamp(ap.get_double("--distill-tau-u", 3.50), 0.0, 20.0));
    cfg.distill_max_ply      = std::clamp(ap.get_int("--distill-max-ply", 42), 0, 60);
    cfg.distill_hl_alpha     = static_cast<float>(std::clamp(ap.get_double("--distill-hl-alpha", 0.50), 0.0, 1.0));
    cfg.adamw_close_weight   = ap.has_flag("--adamw-close-weight");
    cfg.qat_dampen           = static_cast<float>(std::clamp(ap.get_double("--qat-dampen", 0.0), 0.0, 0.5));
    cfg.qat_ema_decay        = static_cast<float>(std::clamp(ap.get_double("--qat-ema-decay", 0.0), 0.0, 0.9999));
    cfg.close_weight_max_ply = std::clamp(ap.get_int("--close-weight-max-ply", 60), 0, 60);
    cfg.close_weight_floor   = static_cast<float>(std::clamp(ap.get_double("--close-weight-floor", 0.20), 0.05, 1.0));
    cfg.qat_jitter_weight    = static_cast<float>(std::clamp(ap.get_double("--qat-jitter-weight", 0.0), 0.0, 2.0));
    cfg.qat_jitter_stride    = std::clamp(ap.get_int("--qat-jitter-stride", 8), 1, 64);
    cfg.wdl_power_alpha      = static_cast<float>(std::clamp(ap.get_double("--wdl-power-alpha", 0.0), 0.0, 0.85));
    cfg.seed                 = ap.get_u64("--seed", 0xC0DE6401ULL);

    p2c::train::P2CorePipelineReport rep{};
    if (arch != "v3") {
        std::fprintf(stderr, "Error: only --arch v3 is supported (got '%s')\n", arch.c_str());
        return 1;
    }
    p2c::train::P2CoreV3Trainer trainer(cfg.seed);
    rep = trainer.train_from_ring_v2(ring_v2, out_p2z, cfg, extra_ptr, dag_ptr, extra2_ptr, extra3_ptr, extra4_ptr);
    const int report_stages = (cfg.num_stages == 60) ? 60 : p2c::eval::P2CoreEval::kDefaultStages;
    std::printf("TrainP2Core: Train=%llu Val=%llu | P1(MAE=%.3f mid20_30=%.3f) -> P2(MAE=%.3f mid20_30=%.3f PairAcc=%.4f nl_stages=%d/%d) | SigRMSE=%.3f | QuantRMS=%.4f (%s) QuantVal(MAE=%.3f mid20_30=%.3f PairAcc=%.4f)",
                static_cast<unsigned long long>(rep.train_count),
                static_cast<unsigned long long>(rep.val_count),
                rep.phase1_val.overall_mae_discs,
                rep.phase1_val.mid20_30_mae,
                rep.phase2_val.overall_mae_discs,
                rep.phase2_val.mid20_30_mae,
                rep.phase2_val.pair_acc,
                rep.nl_stages_enabled, report_stages,
                rep.sigma_rmse_discs,
                rep.quant_rms_discs,
                rep.quant_passed ? "PASS" : "WARN",
                rep.quant_val.overall_mae_discs,
                rep.quant_val.mid20_30_mae,
                rep.quant_val.pair_acc);
    if (arch == "v3" || arch == "v4") {
        std::printf(" Shifts(A=%.2f B=%.2f C=%.2f)", rep.avg_shift_a, rep.avg_shift_b, rep.avg_shift_c);
    }
    if (cfg.train_folded_fm) {
        std::printf(" FM(k=%d%s en=%d/%d valMAE=%.3f)",
                    cfg.fm_rank, cfg.fm_v2_head ? " v2" : "",
                    rep.fm_stages_enabled, report_stages, rep.fm_val_mae_discs);
    }
    if (cfg.train_dual_screlu) {
        std::printf(" DS(H=%d%s%s mob=%d en=%d/%d valMAE=%.3f)",
                    cfg.ds_rank,
                    cfg.ds_l2 ? "+L2" : "",
                    cfg.ds_pat8 ? "+P8" : "",
                    cfg.ds_exact_mob ? 1 : 0,
                    rep.fm_stages_enabled, report_stages, rep.fm_val_mae_discs);
    }
    if (cfg.train_hybrid_v5) {
        std::printf(" V5(4bank H=32+P16+SDOT22 mob=%d en=%d/%d valMAE=%.3f)",
                    cfg.ds_exact_mob ? 1 : 0,
                    rep.fm_stages_enabled, report_stages, rep.fm_val_mae_discs);
    }
    if (cfg.fm_joint_epochs > 0) {
        std::printf(" Joint(ep=%d pw=%.2f valMAE=%.3f)",
                    cfg.fm_joint_epochs, static_cast<double>(cfg.fm_joint_pair_weight),
                    rep.fm_joint_val_mae_discs);
    }
    if (cfg.fm_own_weight > 0.0f && rep.own_sample_count > 0u) {
        std::printf(" Own(n=%llu w=%.2f valMAE=%.3f)",
                    static_cast<unsigned long long>(rep.own_sample_count),
                    static_cast<double>(cfg.fm_own_weight),
                    rep.fm_own_val_mae);
    }
    if (rep.eval_jitter_discs > 0.0) {
        std::printf(" Jitter(all=%.3f eg19_26=%.3f)", rep.eval_jitter_discs, rep.eval_jitter_eg19_26);
    }
    std::printf(" saved=%d (%.1fs)\n", rep.saved ? 1 : 0, rep.elapsed_sec);
    return rep.saved ? 0 : 1;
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

