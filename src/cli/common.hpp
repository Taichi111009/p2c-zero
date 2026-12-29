// Responsibility: Shared CLI utilities (ArgParser, ModelKind, dispatch_eval, MO loaders, CommonSearchCliOpts).
// Contains complete types/functions only; included inside anonymous namespace from src/main.cpp.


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


inline std::shared_ptr<const p2c::eval::EndgameMoEval> load_eg_mo_file(const std::string& path, bool& ok) {
    ok = true;
    if (path.empty()) return nullptr;
    auto mo = std::make_shared<p2c::eval::EndgameMoEval>();
    if (!mo->load(path)) {
        std::fprintf(stderr, "Error: failed to load EndgameMoEval '%s'\n", path.c_str());
        ok = false;
        return nullptr;
    }
    return mo;
}

inline std::shared_ptr<const p2c::eval::MidMoEval> load_mid_mo_file(const std::string& path, bool& ok) {
    ok = true;
    if (path.empty()) return nullptr;
    auto mo = std::make_shared<p2c::eval::MidMoEval>();
    if (!mo->load(path)) {
        std::fprintf(stderr, "Error: failed to load MidMoEval '%s'\n", path.c_str());
        ok = false;
        return nullptr;
    }
    return mo;
}

struct CommonSearchCliOpts {
    int   endgame_empties        = 12;
    int   endgame_wld_empties    = 0;
    int   endgame_mpc_empties    = 0;
    float endgame_mpc_t          = 1.85f;
    int   endgame_mpc_leaf_exact = 12;
    float mpc_t_base             = 1.55f;
    bool  multi_stage_mpc        = false;
    bool  static_mpc             = false;
    bool  fast_gate              = false;
    float fast_gate_mult         = 2.5f;
    bool  fast_move_order        = false;
    bool  midgame_lmr_v2         = false;
    bool  endgame_ladder         = false;
    bool  eg_wld_first           = false;
    bool  cut_asym_mpc           = false;
    float cut_mpc_t_delta        = 0.12f;
    bool  mid_iir                = false;
    int   iir_min_depth          = 6;
    bool  mid_multicut           = false;
    int   multicut_m             = 6;
    int   multicut_c             = 3;
    bool  raw_enable_lmr         = false;
    bool  raw_no_lmr             = false;
    bool  disable_lmr            = true;
    bool  mpc_no_recursive       = false;
    bool  mid_mpc_recursive      = false;
    int   d1_skip_moves_empties  = 20;
    bool  d2_tt_probe            = true;
    float static_mpc_d2_t_offset = 0.35f;
    bool  mid_mpc_d3             = true;
    int   mo_1ply_top_k          = 5;
    int   etc_min_depth          = 6;
    bool  use_corr_hist          = false;
    float corr_hist_scale        = 1.0f;
    bool  mpc_tt_store           = false;
    bool  use_ua_mpc             = false;
    float ua_mpc_strength        = 1.0f;
};

static CommonSearchCliOpts parse_common_search_cli(const ArgParser& ap,
                                                   bool spsa_defaults = false,
                                                   int default_endgame = -1) {
    CommonSearchCliOpts o{};
    const int def_eg = (default_endgame >= 0) ? default_endgame : (spsa_defaults ? 18 : 12);
    o.endgame_empties        = ap.get_int("--endgame", def_eg);
    o.endgame_wld_empties    = ap.get_int("--endgame-wld", 0);
    o.endgame_mpc_empties    = ap.get_int("--endgame-mpc", spsa_defaults ? 26 : 0);
    o.endgame_mpc_t          = static_cast<float>(ap.get_double("--endgame-mpc-t", 1.85));
    o.endgame_mpc_leaf_exact = ap.get_int("--endgame-mpc-leaf", spsa_defaults ? 14 : 12);
    o.mpc_t_base             = static_cast<float>(ap.get_double("--mpc-t-base", spsa_defaults ? 0.95 : 1.55));
    o.multi_stage_mpc        = spsa_defaults ? !ap.has_flag("--no-multi-mpc") : ap.has_flag("--multi-mpc");
    o.static_mpc             = spsa_defaults ? !ap.has_flag("--no-static-mpc") : ap.has_flag("--static-mpc");
    o.fast_gate              = ap.has_flag("--fast-gate");
    o.fast_gate_mult         = static_cast<float>(ap.get_double("--fast-gate-mult", 2.5));
    o.fast_move_order        = ap.has_flag("--fast-mo");
    o.midgame_lmr_v2         = ap.has_flag("--mid-lmr");
    o.endgame_ladder         = spsa_defaults ? !ap.has_flag("--no-eg-ladder") : ap.has_flag("--eg-ladder");
    o.eg_wld_first           = ap.has_flag("--eg-wld-first");
    o.cut_asym_mpc           = ap.has_flag("--cut-asym-mpc");
    o.cut_mpc_t_delta        = static_cast<float>(std::clamp(ap.get_double("--cut-mpc-delta", 0.12), 0.0, 0.50));
    o.mid_iir                = ap.has_flag("--mid-iir");
    o.iir_min_depth          = std::clamp(ap.get_int("--iir-min-depth", 6), 4, 12);
    o.mid_multicut           = ap.has_flag("--mid-multicut");
    o.multicut_m             = std::clamp(ap.get_int("--multicut-m", 6), 2, 12);
    o.multicut_c             = std::clamp(ap.get_int("--multicut-c", 3), 2, 6);
    o.raw_enable_lmr         = o.midgame_lmr_v2 || ap.has_flag("--enable-lmr");
    o.raw_no_lmr             = ap.has_flag("--no-lmr");
    o.disable_lmr            = o.raw_no_lmr ? true : !o.raw_enable_lmr;
    o.mpc_no_recursive       = ap.has_flag("--mpc-no-rec");
    o.mid_mpc_recursive      = ap.has_flag("--mid-mpc-rec");
    o.d1_skip_moves_empties  = ap.get_int("--d1-skip-moves-emp", 20);
    o.d2_tt_probe            = !ap.has_flag("--no-d2-tt-probe");
    o.static_mpc_d2_t_offset = static_cast<float>(ap.get_double("--d2-mpc-offset", 0.35));
    o.mid_mpc_d3             = !ap.has_flag("--no-mid-mpc-d3");
    o.mo_1ply_top_k          = ap.get_int("--mo-1ply-top-k", 5);
    o.etc_min_depth          = ap.get_int("--etc-min-depth", 6);
    o.use_corr_hist          = ap.has_flag("--corr-hist");
    o.corr_hist_scale        = static_cast<float>(ap.get_double("--corr-hist-scale", 1.0));
    o.mpc_tt_store           = ap.has_flag("--mpc-tt-store");
    o.use_ua_mpc             = ap.has_flag("--ua-mpc");
    o.ua_mpc_strength        = std::clamp(static_cast<float>(ap.get_double("--ua-mpc-strength", 1.0)), 0.0f, 2.0f);
    return o;
}

