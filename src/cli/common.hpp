
namespace fs = std::filesystem;

namespace {

static bool safe_create_directories(const fs::path& dir) noexcept {
    if (dir.empty()) return true;
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) {
        std::fprintf(stderr, "Error: failed to create directory '%s': %s\n",
                     dir.c_str(), ec.message().c_str());
        return false;
    }
    return true;
}

static bool safe_create_parent_dir(const std::string& file_path) noexcept {
    const fs::path p(file_path);
    if (!p.has_parent_path()) return true;
    return safe_create_directories(p.parent_path());
}

inline bool is_existing_nonempty_file(const std::string& p) {
    std::error_code ec;
    return fs::exists(p, ec) && !ec && fs::file_size(p, ec) > 0 && !ec;
}

enum class ModelKind {
    Null,
    Mobility,
    P2CoreV3,
    P2CoreV3Lin
};

inline bool parse_model_kind(const std::string& s, ModelKind& out) {
    if (s == "null")          { out = ModelKind::Null; return true; }
    if (s == "mobility")      { out = ModelKind::Mobility; return true; }
    if (s == "p2core_v3")     { out = ModelKind::P2CoreV3; return true; }
    if (s == "p2core_v3_lin") { out = ModelKind::P2CoreV3Lin; return true; }
    return false;
}

inline const char* model_kind_name(ModelKind mk) noexcept {
    switch (mk) {
        case ModelKind::Null:        return "null";
        case ModelKind::Mobility:    return "mobility";
        case ModelKind::P2CoreV3:    return "p2core_v3";
        case ModelKind::P2CoreV3Lin: return "p2core_v3_lin";
    }
    return "unknown";
}

struct ArgParser {
    int argc;
    char** argv;
    mutable std::unordered_set<std::string> consumed_flags{};

    bool has_flag(const std::string& key) const {
        consumed_flags.insert(key);
        for (int i = 2; i < argc; ++i) {
            if (key == argv[i]) return true;
        }
        return false;
    }

    std::string get_str(const std::string& key, const std::string& def = "") const {
        consumed_flags.insert(key);
        bool found = false;
        std::string val;
        for (int i = 2; i < argc; ++i) {
            if (key == argv[i]) {
                if (i + 1 >= argc || (argv[i + 1][0] == '-' && argv[i + 1][1] == '-')) {
                    std::fprintf(stderr, "Warning: option '%s' missing value before '%s'; ignoring\n",
                                 key.c_str(), (i + 1 < argc) ? argv[i + 1] : "<EOF>");
                } else {
                    found = true;
                    val = argv[i + 1];
                    ++i;
                }
            }
        }
        return found ? val : def;
    }

    int check_unknown_flags() const {
        int unk = 0;
        for (int i = 2; i < argc; ++i) {
            const char* a = argv[i];
            if (a[0] == '-' && a[1] == '-' && a[2] != '\0') {
                if (consumed_flags.find(a) == consumed_flags.end()) {
                    std::fprintf(stderr, "Warning: unrecognized option '%s'\n", a);
                    ++unk;
                }
            }
        }
        return unk;
    }

    int get_int(const std::string& key, int def) const {
        const std::string v = get_str(key);
        if (v.empty()) return def;
        errno = 0;
        char* endp = nullptr;
        const long long parsed = std::strtoll(v.c_str(), &endp, 10);
        if (errno == ERANGE || endp == v.c_str() || *endp != '\0' ||
            parsed < static_cast<long long>(INT_MIN) || parsed > static_cast<long long>(INT_MAX)) {
            std::fprintf(stderr, "Warning: invalid integer '%s' for '%s'; using default %d\n",
                         v.c_str(), key.c_str(), def);
            return def;
        }
        return static_cast<int>(parsed);
    }

    double get_double(const std::string& key, double def) const {
        const std::string v = get_str(key);
        if (v.empty()) return def;
        errno = 0;
        char* endp = nullptr;
        const double parsed = std::strtod(v.c_str(), &endp);
        if (errno == ERANGE || endp == v.c_str() || *endp != '\0' || !std::isfinite(parsed)) {
            std::fprintf(stderr, "Warning: invalid float '%s' for '%s'; using default %g\n",
                         v.c_str(), key.c_str(), def);
            return def;
        }
        return parsed;
    }

    uint64_t get_u64(const std::string& key, uint64_t def) const {
        const std::string v = get_str(key);
        if (v.empty()) return def;
        size_t pos = 0;
        while (pos < v.size() && (v[pos] == ' ' || v[pos] == '\t')) ++pos;
        if (pos >= v.size() || v[pos] == '-') {
            std::fprintf(stderr, "Warning: invalid uint64 '%s' for '%s'; using default %llu\n",
                         v.c_str(), key.c_str(), static_cast<unsigned long long>(def));
            return def;
        }
        errno = 0;
        char* endp = nullptr;
        const unsigned long long parsed = std::strtoull(v.c_str(), &endp, 10);
        if (errno == ERANGE || endp == v.c_str() || *endp != '\0') {
            std::fprintf(stderr, "Warning: invalid uint64 '%s' for '%s'; using default %llu\n",
                         v.c_str(), key.c_str(), static_cast<unsigned long long>(def));
            return def;
        }
        return static_cast<uint64_t>(parsed);
    }
};

template <typename Fn>
inline bool dispatch_eval(ModelKind mk, const std::string& weights_path, Fn&& fn,
                          const std::string& /*pwl_csv*/ = "",
                          const std::string& /*fg_csv*/ = "") {
    using namespace p2c::eval;
    switch (mk) {
        case ModelKind::Null: {
            fn(NullEval{});
            return true;
        }
        case ModelKind::Mobility: {
            fn(MobilityEval{});
            return true;
        }
        case ModelKind::P2CoreV3:
        case ModelKind::P2CoreV3Lin: {
            const bool use_sig = false;
            auto w = std::make_shared<P2CoreV3Eval::Weights>();
            if (!weights_path.empty() && !w->load(weights_path)) {
                std::fprintf(stderr, "Error: failed to load P2CoreV3 .p2z from '%s'\n", weights_path.c_str());
                return false;
            }
            P2CoreV3Eval ev(w, mk == ModelKind::P2CoreV3, use_sig);
            fn(ev);
            return true;
        }
    }
    return false;
}

inline std::shared_ptr<const p2c::eval::EndgameMoEval> load_eg_mo_file(const std::string& path, bool& ok);
inline std::shared_ptr<const p2c::eval::MidMoEval> load_mid_mo_file(const std::string& path, bool& ok);

template <typename EvalT>
inline bool append_pool_eval_same_type(ModelKind mk, const std::string& path,
                                       const std::string& /*pwl_csv*/,
                                       const std::string& /*fg_csv*/,
                                       std::vector<EvalT>& out_pool) {
    using namespace p2c::eval;
    if constexpr (std::is_same_v<EvalT, P2CoreV3Eval>) {
        if (mk != ModelKind::P2CoreV3 && mk != ModelKind::P2CoreV3Lin) return false;
        auto w = std::make_shared<P2CoreV3Eval::Weights>();
        if (!w->load(path)) return false;
        out_pool.emplace_back(w, mk == ModelKind::P2CoreV3, false);
        return true;
    } else {
        (void)mk; (void)path; (void)out_pool;
        return false;
    }
}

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

inline int cmd_train_eg_mo_v3(const ArgParser& ap) {
    const std::string ring_v2_p       = ap.get_str("--ring-v2", "");
    const std::string ring_v2_extra_p = ap.get_str("--ring-v2-extra", "");
    const uint64_t    ring_cap        = ap.get_u64("--ring-cap", 50000000ULL);
    const std::string out_path        = ap.get_str("--out", "eg_mo_v3.egmo");
    const int         num_stages      = (ap.get_int("--v3-stages", 1) == 2) ? 2 : 1;
    const uint64_t    max_samples     = std::max<uint64_t>(256ULL, ap.get_u64("--max-samples", 2500000ULL));
    const int         epochs          = std::clamp(ap.get_int("--epochs", 30), 1, 500);
    const double      base_lr         = std::clamp(ap.get_double("--lr", 0.08), 1e-4, 2.0);
    const double      huber_delta     = std::clamp(ap.get_double("--huber-delta", 4.0), 0.5, 32.0);
    const int         nthreads        = std::max(1, ap.get_int("--threads", 4));

    if (ring_v2_p.empty()) {
        std::fprintf(stderr, "Error: train-eg-mo --v3 requires --ring-v2 <path>\n");
        return 1;
    }
    if (!safe_create_parent_dir(out_path)) return 1;

    const uint64_t v2_cap = ap.has_flag("--ring-cap") ? ring_cap : 0ULL;
    std::vector<std::string> ring_paths;
    ring_paths.push_back(ring_v2_p);
    if (!ring_v2_extra_p.empty()) {
        ring_paths.push_back(ring_v2_extra_p);
    }

    constexpr int kStates = p2c::eval::EndgameMoEval::kV3NumStates;
    constexpr int kPats   = p2c::eval::EndgameMoEval::kV3NumPatterns;
    const auto& tbl  = p2c::eval::EndgameMoEval::tables_v3();
    const auto& cmap = tbl.canon_map;
    const auto& po   = tbl.pat_offset;

    struct alignas(32) CompactSampleV3 {
        uint16_t local_c[kPats];
        int8_t   y_q2;
        uint8_t  empties;
        uint8_t  weight_q6;
        uint8_t  pad;
    };
    static_assert(sizeof(CompactSampleV3) == 32, "CompactSampleV3 must be 32 bytes");

    constexpr size_t kMaxVal = 100000u;
    std::vector<CompactSampleV3> train_samples;
    std::vector<CompactSampleV3> val_samples;
    train_samples.reserve(static_cast<size_t>(std::min<uint64_t>(max_samples, 2500000ULL)));
    val_samples.reserve(std::min<size_t>(kMaxVal, 100000u));

    std::unordered_set<uint64_t> seen_keys;
    seen_keys.reserve(static_cast<size_t>(std::min<uint64_t>(max_samples + kMaxVal, 2600000ULL)));

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t scanned_total = 0;
    uint64_t outliers_skipped = 0;

    for (size_t ri = 0; ri < ring_paths.size(); ++ri) {
        const auto& rpath = ring_paths[ri];
        if (train_samples.size() >= max_samples && val_samples.size() >= kMaxVal) break;

        const uint64_t rcap = (ri == 0) ? v2_cap : 0ULL;
        p2c::train::MmapRingBufferV2 ring;
        if (!ring.open(rpath, rcap, false, true) || ring.size() == 0) {
            std::fprintf(stderr, "Error: v2 ring buffer '%s' missing or empty\n", rpath.c_str());
            return 1;
        }
        const uint64_t rsz = ring.size();
        for (uint64_t k = rsz; k > 0ULL; --k) {
            if (train_samples.size() >= max_samples && val_samples.size() >= kMaxVal) break;
            ++scanned_total;
            const auto& s = ring.at_logical(k - 1ULL);
            if (s.weight_q8 == 0u || (s.flags & p2c::S32_IS_LEAF_RESEARCH) != 0u) continue;
            const int ts_bk = p2c::train::sample_ts_bound_kind(s);
            if (ts_bk == 1 || ts_bk == -1) continue;
            const int emp = 64 - p2c::bb::popcount(s.P | s.O);
            if (emp < 10 || emp > 28) continue;

            const uint64_t key = p2c::hash_board_d4_canonical(s.P, s.O);
            const bool is_val = ((key % 20ULL) == 0ULL);
            if (is_val) {
                if (val_samples.size() >= kMaxVal) continue;
            } else {
                if (train_samples.size() >= max_samples) continue;
            }

            const bool is_exact = ((s.flags & p2c::S32_ENDGAME_EXACT) != 0u) || (s.depth_eff >= 64u);
            double y = 0.0;
            if (is_exact || emp <= 20) {
                y = std::clamp(p2c::q8_to_discs(s.td_anchor_q8), -64.0, 64.0);
            } else {
                const double leaf_d = std::clamp(p2c::q8_to_discs(s.leaf_val_q8), -64.0, 64.0);
                const double td_d   = std::clamp(p2c::q8_to_discs(s.td_anchor_q8), -64.0, 64.0);
                const bool is_offpol = (s.flags & p2c::S32_OFFPOLICY_TRUNC) != 0u;
                if (!is_offpol && std::abs(leaf_d - td_d) > 14.0) {
                    ++outliers_skipped;
                    continue;
                }
                y = is_offpol ? leaf_d : (0.7 * leaf_d + 0.3 * td_d);
            }

            if (!seen_keys.insert(key).second) continue;

            uint32_t off[kPats];
            p2c::eval::EndgameMoEval::compute_offsets_v3(s.P, s.O, off);
            CompactSampleV3 cs{};
            for (int p = 0; p < kPats; ++p) {
                cs.local_c[p] = static_cast<uint16_t>(cmap[off[p]] - po[static_cast<size_t>(p)]);
            }
            cs.y_q2 = static_cast<int8_t>(std::clamp<long>(std::lround(y * 2.0), -127L, 127L));
            cs.empties = static_cast<uint8_t>(emp);
            const double w_band = (emp >= 12 && emp <= 24) ? 1.0 : 0.5;
            const double close_w = 1.0 / (1.0 + (y / 16.0) * (y / 16.0));
            cs.weight_q6 = static_cast<uint8_t>(std::clamp<long>(std::lround(w_band * close_w * 64.0), 1L, 255L));
            cs.pad = 0u;

            if (is_val) {
                val_samples.push_back(cs);
            } else {
                train_samples.push_back(cs);
            }
        }
    }

    if (train_samples.size() < 64u) {
        std::fprintf(stderr, "Error: insufficient endgame [10..28] samples (train=%zu, val=%zu)\n",
                     train_samples.size(), val_samples.size());
        return 1;
    }

    const double extract_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("TrainEgMo v3 (stages=%d): train=%zu val=%zu (scanned=%llu, outliers=%llu, %.2fs)\n",
                num_stages, train_samples.size(), val_samples.size(),
                static_cast<unsigned long long>(scanned_total),
                static_cast<unsigned long long>(outliers_skipped),
                extract_sec);

    const size_t total_w = static_cast<size_t>(num_stages) * static_cast<size_t>(kStates);
    std::vector<float> w_fp(total_w, 0.0f);
    std::vector<float> g2_fp(total_w, 0.0f);
    struct alignas(64) ParityBias {
        float b  = 0.0f;
        float g2 = 0.0f;
    };
    ParityBias pb[2]{};

    const float lr_f    = static_cast<float>(base_lr);
    const float delta_f = static_cast<float>(huber_delta);
    constexpr float kL2 = 1e-5f;

    auto eval_val_fp = [&](double& out_mae, double& out_rmse) {
        if (val_samples.empty()) { out_mae = 0.0; out_rmse = 0.0; return; }
        double abs_s = 0.0, sq_s = 0.0;
        for (const auto& s : val_samples) {
            const int par   = s.empties & 1;
            const int stage = (num_stages == 2) ? par : 0;
            const float* w  = w_fp.data() + static_cast<size_t>(stage) * static_cast<size_t>(kStates);
            float pred = pb[par].b;
            for (int p = 0; p < kPats; ++p) {
                pred += w[po[static_cast<size_t>(p)] + s.local_c[p]];
            }
            const double d = static_cast<double>(pred) - static_cast<double>(s.y_q2) * 0.5;
            abs_s += std::abs(d);
            sq_s  += d * d;
        }
        const double inv = 1.0 / static_cast<double>(val_samples.size());
        out_mae  = abs_s * inv;
        out_rmse = std::sqrt(sq_s * inv);
    };

    const bool parallel_parity = (num_stages == 2 && nthreads >= 2);
    const bool use_minibatch   = (num_stages == 1);
    const int  mb_threads      = std::max(1, nthreads);
    std::vector<uint32_t> order;
    std::vector<uint32_t> order_par[2];
    if (parallel_parity) {
        for (size_t i = 0; i < train_samples.size(); ++i) {
            order_par[train_samples[i].empties & 1].push_back(static_cast<uint32_t>(i));
        }
    } else {
        order.resize(train_samples.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<uint32_t>(i);
    }

    struct MbGradBuf {
        std::vector<uint32_t> idx;
        std::vector<float>    val;
        std::vector<uint8_t>  par;
    };
    std::unique_ptr<p2c::train::detail::LocalTrainerPool> mb_pool;
    std::vector<MbGradBuf> mb_bufs;
    std::vector<uint32_t>  mb_stamps;
    std::vector<double>    mb_acc;
    std::vector<uint32_t>  mb_cnt;
    std::vector<uint32_t>  mb_touched;
    uint32_t               mb_gen = 0u;
    if (use_minibatch) {
        if (mb_threads >= 2) {
            mb_pool = std::make_unique<p2c::train::detail::LocalTrainerPool>(mb_threads);
        }
        mb_bufs.resize(static_cast<size_t>(mb_threads));
        mb_stamps.assign(static_cast<size_t>(kStates), 0u);
        mb_acc.assign(static_cast<size_t>(kStates), 0.0);
        mb_cnt.assign(static_cast<size_t>(kStates), 0u);
        mb_touched.reserve(4096u);
    }

    auto run_order = [&](const std::vector<uint32_t>& ord_vec) {
        for (uint32_t sidx : ord_vec) {
            const auto& s = train_samples[sidx];
            const int par   = s.empties & 1;
            const int stage = (num_stages == 2) ? par : 0;
            float* w  = w_fp.data() + static_cast<size_t>(stage) * static_cast<size_t>(kStates);
            float* g2 = g2_fp.data() + static_cast<size_t>(stage) * static_cast<size_t>(kStates);

            float pred = pb[par].b;
            for (int p = 0; p < kPats; ++p) {
                pred += w[po[static_cast<size_t>(p)] + s.local_c[p]];
            }
            const float y     = static_cast<float>(s.y_q2) * 0.5f;
            const float w_s   = static_cast<float>(s.weight_q6) * (1.0f / 64.0f);
            const float diff  = pred - y;
            const float adiff = std::abs(diff);
            const float h_g   = (adiff <= delta_f) ? diff : (diff > 0.0f ? delta_f : -delta_f);
            const float g_b   = w_s * h_g;

            const float gb2 = pb[par].g2 + g_b * g_b;
            pb[par].g2 = gb2;
            pb[par].b -= lr_f * g_b / std::sqrt(gb2 + 1e-6f);

            for (int p = 0; p < kPats; ++p) {
                const uint32_t idx = po[static_cast<size_t>(p)] + s.local_c[p];
                const float wi  = w[idx];
                const float gi  = g_b + kL2 * wi;
                const float acc = g2[idx] + gi * gi;
                g2[idx] = acc;
                w[idx]  = wi - lr_f * gi / std::sqrt(acc + 1e-6f);
            }
        }
    };

    const auto t_train0 = std::chrono::steady_clock::now();
    for (int ep = 1; ep <= epochs; ++ep) {
        const uint64_t seed = 0xE6300300ULL + static_cast<uint64_t>(ep) * 0x9E3779B97F4A7C15ULL;
        if (parallel_parity) {
            std::mt19937_64 rng0(seed);
            std::mt19937_64 rng1(seed ^ 0xD1B54A32D192ED03ULL);
            std::shuffle(order_par[0].begin(), order_par[0].end(), rng0);
            std::shuffle(order_par[1].begin(), order_par[1].end(), rng1);
            std::thread th1([&]() { run_order(order_par[1]); });
            run_order(order_par[0]);
            th1.join();
        } else if (use_minibatch) {
            std::mt19937_64 rng(seed);
            std::shuffle(order.begin(), order.end(), rng);
            constexpr size_t kMbSize = 2048u;
            const size_t N_ord = order.size();
            float* const w  = w_fp.data();
            float* const g2 = g2_fp.data();
            for (size_t b0 = 0; b0 < N_ord; b0 += kMbSize) {
                const size_t bs = std::min(kMbSize, N_ord - b0);
                auto eval_mb_chunk = [&](int tid) {
                    auto& tb = mb_bufs[static_cast<size_t>(tid)];
                    tb.idx.clear();
                    tb.val.clear();
                    tb.par.clear();
                    const size_t i0 = (bs * static_cast<size_t>(tid)) / static_cast<size_t>(mb_threads);
                    const size_t i1 = (bs * static_cast<size_t>(tid + 1)) / static_cast<size_t>(mb_threads);
                    for (size_t i = i0; i < i1; ++i) {
                        const auto& s = train_samples[order[b0 + i]];
                        const int par = s.empties & 1;
                        float pred = pb[par].b;
                        uint32_t offs[kPats];
                        for (int p = 0; p < kPats; ++p) {
                            const uint32_t idx = po[static_cast<size_t>(p)] + s.local_c[p];
                            offs[p] = idx;
                            pred += w[idx];
                        }
                        const float y     = static_cast<float>(s.y_q2) * 0.5f;
                        const float w_s   = static_cast<float>(s.weight_q6) * (1.0f / 64.0f);
                        const float diff  = pred - y;
                        const float adiff = std::abs(diff);
                        const float h_g   = (adiff <= delta_f) ? diff : (diff > 0.0f ? delta_f : -delta_f);
                        const float g_b   = w_s * h_g;
                        tb.par.push_back(static_cast<uint8_t>(par));
                        for (int p = 0; p < kPats; ++p) {
                            tb.idx.push_back(offs[p]);
                            tb.val.push_back(g_b);
                        }
                    }
                };
                if (mb_threads >= 2) mb_pool->run(eval_mb_chunk);
                else eval_mb_chunk(0);

                double gbs[2]{0.0, 0.0};
                uint32_t bcnts[2]{0u, 0u};
                for (int t = 0; t < mb_threads; ++t) {
                    const auto& tb = mb_bufs[static_cast<size_t>(t)];
                    for (size_t j = 0; j < tb.par.size(); ++j) {
                        const int par = static_cast<int>(tb.par[j]);
                        gbs[par] += static_cast<double>(tb.val[j * static_cast<size_t>(kPats)]);
                        ++bcnts[par];
                    }
                }
                for (int par = 0; par < 2; ++par) {
                    if (bcnts[par] == 0u) continue;
                    const float g_mean = static_cast<float>(gbs[par] / static_cast<double>(bcnts[par]));
                    const float gb2 = pb[par].g2 + g_mean * g_mean;
                    pb[par].g2 = gb2;
                    pb[par].b -= lr_f * g_mean / std::sqrt(gb2 + 1e-6f);
                }

                if (++mb_gen == 0u) {
                    std::fill(mb_stamps.begin(), mb_stamps.end(), 0u);
                    mb_gen = 1u;
                }
                mb_touched.clear();
                for (int t = 0; t < mb_threads; ++t) {
                    const auto& tb = mb_bufs[static_cast<size_t>(t)];
                    const size_t m = tb.idx.size();
                    for (size_t k = 0; k < m; ++k) {
                        const uint32_t idx = tb.idx[k];
                        if (mb_stamps[idx] != mb_gen) {
                            mb_stamps[idx] = mb_gen;
                            mb_acc[idx]    = static_cast<double>(tb.val[k]);
                            mb_cnt[idx]    = 1u;
                            mb_touched.push_back(idx);
                        } else {
                            mb_acc[idx] += static_cast<double>(tb.val[k]);
                            ++mb_cnt[idx];
                        }
                    }
                }
                for (uint32_t idx : mb_touched) {
                    const float wi  = w[idx];
                    const float gi  = static_cast<float>(mb_acc[idx] / static_cast<double>(mb_cnt[idx])) + kL2 * wi;
                    const float acc = g2[idx] + gi * gi;
                    g2[idx] = acc;
                    w[idx]  = wi - lr_f * gi / std::sqrt(acc + 1e-6f);
                }
            }
        } else {
            std::mt19937_64 rng(seed);
            std::shuffle(order.begin(), order.end(), rng);
            run_order(order);
        }

        if (ep == 1 || ep == epochs || (ep % 5) == 0) {
            double mae = 0.0, rmse = 0.0;
            eval_val_fp(mae, rmse);
            std::printf("  [ep %2d/%2d] val_MAE=%.3f val_RMSE=%.3f bias=[%.3f, %.3f]\n",
